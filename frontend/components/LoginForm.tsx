"use client";

import { useEffect, useState } from "react";
import { Icon } from "./Icon";

export default function LoginForm() {
  const [error, setError] = useState<string | null>(null);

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
        <span className="eyebrow">Private workspace</span>
        <h1>Turn your documents into a source of truth.</h1>
        <p>
          Search across the knowledge you ingest, follow evidence back to its
          source, and keep every conversation grounded.
        </p>
        <div className="login-proof">
          <span><Icon name="check" size={16} /> Secure Cognito sign-in</span>
          <span><Icon name="check" size={16} /> Session-aware answers</span>
          <span><Icon name="check" size={16} /> Citation-first retrieval</span>
        </div>
      </section>
      <section className="login-card" aria-labelledby="login-title">
        <span className="brand-mark"><Icon name="spark" size={18} /></span>
        <h2 id="login-title">Welcome to Relay</h2>
        <p>Continue with your account or create a new one.</p>
        <button type="button" className="button button-primary button-block" onClick={() => startAuth("signin")}>
          Sign in <Icon name="arrow" size={18} />
        </button>
        <button type="button" className="button button-secondary button-block" onClick={() => startAuth("signup")}>
          Create account
        </button>
        {error && <p role="alert" className="form-error">{error}</p>}
        <small>Account confirmation and password reset are handled securely by Amazon Cognito.</small>
      </section>
    </div>
  );
}
