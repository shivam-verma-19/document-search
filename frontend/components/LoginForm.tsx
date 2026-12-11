"use client";

import { useEffect, useState } from "react";

export default function LoginForm() {
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const errorCode = new URLSearchParams(window.location.search).get("error");
    if (errorCode === "callback_failed") {
      setError("Sign-in could not be completed. Please try again.");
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
    <section
      style={{
        padding: 28,
        maxWidth: 480,
        margin: "48px auto",
        border: "1px solid var(--border-color)",
        borderRadius: 12,
        background: "var(--bg-secondary)",
      }}
    >
      <h1 style={{ marginBottom: 12 }}>Access RAG Platform</h1>
      <p style={{ color: "var(--text-secondary)", marginBottom: 20 }}>
        Sign in with your existing account, or create a new account with a
        verified email address.
      </p>
      <button
        type="button"
        onClick={() => startAuth("signin")}
        style={{ width: "100%", padding: 12, marginBottom: 12 }}
      >
        Sign in
      </button>
      <button
        type="button"
        onClick={() => startAuth("signup")}
        style={{
          width: "100%",
          padding: 12,
          background: "transparent",
          border: "1px solid var(--accent-color)",
        }}
      >
        Create account
      </button>
      {error && (
        <p role="alert" style={{ color: "var(--accent-danger)", marginTop: 12 }}>
          {error}
        </p>
      )}
      <p
        style={{
          color: "var(--text-secondary)",
          fontSize: "0.85rem",
          marginTop: 16,
        }}
      >
        Password reset and account confirmation are handled securely by
        Amazon Cognito.
      </p>
    </section>
  );
}
