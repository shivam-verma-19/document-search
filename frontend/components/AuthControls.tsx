"use client";

import Link from "next/link";
import { useAuth } from "./AuthProvider";
import { Icon } from "./Icon";

export default function AuthControls() {
  const { status, signOut } = useAuth();

  if (status === "checking") {
    return <span className="session-status" aria-live="polite">Checking session</span>;
  }
  if (status === "authenticated") {
    return (
      <button
        type="button"
        onClick={() => void signOut()}
        className="auth-button"
      >
        <Icon name="logout" size={17} />
        <span>Sign out</span>
      </button>
    );
  }

  return (
    <Link href="/login" className="auth-button">
      <span>Sign in</span>
      <Icon name="arrow" size={17} />
    </Link>
  );
}
