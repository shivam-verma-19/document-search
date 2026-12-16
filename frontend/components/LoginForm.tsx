"use client";

import { useEffect, useState } from "react";
import { Icon } from "./Icon";

export default function LoginForm() {
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"signin" | "signup">("signin");

  useEffect(() => {
    const errorCode = new URLSearchParams(window.location.search).get("error");
    if (errorCode === "callback_failed") {
      setError(
        "We couldn’t finish signing you in. Please try again or return to the sign-in page.",
      );
    }
  }, []);

  const startAuth = (mode: "signin" | "signup") => {
    const params = new URLSearchParams(window.location.search);
    const returnTo = params.get("returnTo") || "/";
    window.location.assign(
      `/api/auth/login?returnTo=${encodeURIComponent(returnTo)}&mode=${mode}`,
    );
  };

  return (
    <div className="login-layout">
      <section className="login-story">
        <div className="login-story-copy">
          <span className="eyebrow">A quieter way to find what matters</span>
          <h1>
            Good answers
            <br />
            have <em>good sources.</em>
          </h1>
          <p>
            Bring your documents together, ask better questions, and follow
            every answer back to the page it came from.
          </p>
          <div className="login-proof" aria-label="Workspace features">
            <span>
              <Icon name="check" size={16} /> Answers linked to sources
            </span>
            <span>
              <Icon name="check" size={16} /> Your own private workspace
            </span>
          </div>
        </div>

        <div className="login-visual" aria-hidden="true">
          <div className="login-visual-heading">
            <span>RELAY / LIBRARY</span>
            <span className="login-live-indicator">
              <i /> INDEXED
            </span>
          </div>
          <div className="login-search-preview">
            <Icon name="search" size={17} />
            <span>What did customers ask for?</span>
            <kbd>↵</kbd>
          </div>
          <article className="login-result-preview">
            <div className="login-result-meta">
              <span>
                <Icon name="document" size={15} /> INTERVIEW NOTES
              </span>
              <span>PAGE 08</span>
            </div>
            <h2>Patterns in the feedback</h2>
            <p>
              Teams want a simpler way to{" "}
              <mark>find the original context</mark> behind a decision.
            </p>
            <div className="login-result-footer">
              <span className="login-source-avatar">N</span>
              <span>Northstar research <b>·</b> 4 matching passages</span>
              <Icon name="arrow" size={16} />
            </div>
          </article>
          <div className="login-visual-caption">
            <span>SEARCH WITH CONTEXT</span>
            <span>01 — 03</span>
          </div>
        </div>
      </section>
      <section className="login-card" aria-labelledby="login-title">
        <div className="login-card-heading">
          <span className="login-card-kicker">YOUR WORKSPACE AWAITS</span>
          <span className="brand-mark">
            <Icon name="spark" size={18} />
          </span>
        </div>
        <h2 id="login-title">{mode === "signin" ? "Welcome back." : "Make room for clarity."}</h2>
        <p className="login-card-intro">
          {mode === "signin"
            ? "Pick up where your documents left off."
            : "Create an account to start building your library."}
        </p>

        <div className="login-mode-switch" aria-label="Choose an account action">
          <button
            type="button"
            aria-pressed={mode === "signin"}
            className={mode === "signin" ? "active" : ""}
            onClick={() => setMode("signin")}
          >
            Sign in
          </button>
          <button
            type="button"
            aria-pressed={mode === "signup"}
            className={mode === "signup" ? "active" : ""}
            onClick={() => setMode("signup")}
          >
            Create account
          </button>
        </div>

        <button
          type="button"
          className="button button-primary button-block login-continue"
          onClick={() => startAuth(mode)}
        >
          {mode === "signin" ? "Continue to sign in" : "Create your account"}
          <Icon name="arrow" size={18} />
        </button>
        <p className="login-redirect-note">
          You’ll continue to our secure sign-in provider.
        </p>

        {error && (
          <p role="alert" aria-live="polite" className="form-error">
            {error}
          </p>
        )}

        <div className="login-card-foot">
          <span className="login-lock">
            <Icon name="check" size={14} />
          </span>
          <small>
            Your documents stay private. Account verification and password
            recovery are handled securely.
          </small>
        </div>
      </section>
    </div>
  );
}
