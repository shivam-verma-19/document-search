import { NextRequest, NextResponse } from "next/server";
import {
  clearAuthCookies,
  clearOAuthCookies,
  getAuthConfig,
  getReturnTo,
  OAUTH_STATE_COOKIE,
  OAUTH_VERIFIER_COOKIE,
  RETURN_TO_COOKIE,
  setAuthCookies,
  type CognitoTokens,
} from "../../../../lib/auth";
import { apiErrorResponse } from "../../../../lib/api-error-response";

type CallbackFailureStage =
  | "oauth_state"
  | "oauth_provider"
  | "pkce_verifier"
  | "authorization_code"
  | "token_exchange_http"
  | "token_exchange_response"
  | "token_exchange_exception";

function failedLogin(
  baseUrl: URL,
  stage: CallbackFailureStage,
  reason: string,
  details?: unknown,
): NextResponse {
  const response = NextResponse.redirect(
    new URL("/login?error=callback_failed", baseUrl),
  );
  clearAuthCookies(response);
  const detailsSummary =
    details === undefined ? "details=none" : `details_type=${typeof details}`;
  console.error(`[auth/callback] ${stage}: ${reason} (${detailsSummary})`);
  return response;
}

export async function GET(request: NextRequest) {
  let config;
  try {
    config = getAuthConfig();
  } catch (error) {
    console.error("Cognito callback configuration error:", error);
    return apiErrorResponse(
      503,
      "AUTH_CONFIGURATION_ERROR",
      "Sign-in is temporarily unavailable. Please try again later.",
    );
  }

  const returnedState = request.nextUrl.searchParams.get("state");
  const expectedState = request.cookies.get(OAUTH_STATE_COOKIE)?.value;
  const verifier = request.cookies.get(OAUTH_VERIFIER_COOKIE)?.value;
  const code = request.nextUrl.searchParams.get("code");
  const oauthError = request.nextUrl.searchParams.get("error");
  const oauthErrorDescription =
    request.nextUrl.searchParams.get("error_description");
  const returnTo = request.cookies.get(RETURN_TO_COOKIE)?.value || "/";

  if (!returnedState || !expectedState || returnedState !== expectedState) {
    return failedLogin(
      config.baseUrl,
      "oauth_state",
      `Invalid OAuth state (returned=${returnedState ? "present" : "missing"}, expected=${expectedState ? "present" : "missing"}).`,
    );
  }
  if (oauthError) {
    return failedLogin(
      config.baseUrl,
      "oauth_provider",
      `Cognito returned OAuth error ${oauthError}.`,
      oauthErrorDescription
        ? `Provider description: ${oauthErrorDescription}`
        : "No provider description was returned.",
    );
  }
  if (!verifier) {
    return failedLogin(
      config.baseUrl,
      "pkce_verifier",
      "Missing OAuth PKCE verifier cookie.",
    );
  }
  if (!code) {
    return failedLogin(
      config.baseUrl,
      "authorization_code",
      "Missing OAuth authorization code query parameter.",
    );
  }

  let tokens: CognitoTokens;
  try {
    const tokenResponse = await fetch(`${config.domain}/oauth2/token`, {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        grant_type: "authorization_code",
        client_id: config.clientId,
        code,
        redirect_uri: config.callbackUrl,
        code_verifier: verifier,
      }),
      cache: "no-store",
      signal: AbortSignal.timeout(10000),
    });

    if (!tokenResponse.ok) {
      let responseDetails = "";
      try {
        responseDetails = (await tokenResponse.text()).slice(0, 2000);
      } catch {
        responseDetails = "Could not read the token endpoint error response.";
      }
      return failedLogin(
        config.baseUrl,
        "token_exchange_http",
        `Token exchange returned HTTP ${tokenResponse.status} ${tokenResponse.statusText || ""}.`,
        responseDetails || "The token endpoint returned an empty error body.",
      );
    }

    const responseBody = (await tokenResponse.json()) as Partial<CognitoTokens>;
    if (
      typeof responseBody.access_token !== "string" ||
      typeof responseBody.refresh_token !== "string"
    ) {
      return failedLogin(
        config.baseUrl,
        "token_exchange_response",
        "Token exchange did not return an access and refresh token.",
      );
    }
    tokens = {
      access_token: responseBody.access_token,
      refresh_token: responseBody.refresh_token,
      expires_in: responseBody.expires_in,
    };
  } catch (error) {
    return failedLogin(
      config.baseUrl,
      "token_exchange_exception",
      error instanceof Error ? error.message : "Token exchange failed.",
      error,
    );
  }

  const destination = getReturnTo(returnTo, config.baseUrl);
  const response = NextResponse.redirect(new URL(destination, config.baseUrl));
  setAuthCookies(response, tokens);
  clearOAuthCookies(response);
  return response;
}
