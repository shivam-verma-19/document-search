"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { ErrorBoundary } from "../components/ErrorBoundary";
import AuthControls from "../components/AuthControls";
import { AuthProvider } from "../components/AuthProvider";
import { Icon } from "../components/Icon";
import "./globals.css";

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const pathname = usePathname();
  const [menuOpen, setMenuOpen] = useState(false);
  const isLoginPage = pathname === "/login";

  const navItems = [
    { name: "Overview", href: "/", icon: "dashboard" as const },
    { name: "Ask", href: "/chat", icon: "chat" as const },
    { name: "Ingest", href: "/upload", icon: "upload" as const },
    { name: "Metrics", href: "/metrics", icon: "metrics" as const },
  ];

  return (
    <html lang="en">
      <head>
        <title>Relay — Document Intelligence</title>
        <meta name="description" content="A focused document intelligence workspace." />
      </head>
      <body>
        <AuthProvider>
          <div className="app-shell">
            {!isLoginPage && (
              <header className="topbar">
                <Link href="/" className="brand" aria-label="Relay overview">
                  <span className="brand-mark"><Icon name="spark" size={18} /></span>
                  <span>Relay</span>
                </Link>
                <button
                  className="icon-button mobile-menu-button"
                  type="button"
                  aria-label="Toggle navigation"
                  aria-expanded={menuOpen}
                  onClick={() => setMenuOpen((open) => !open)}
                >
                  <Icon name="menu" />
                </button>
                <div className={`topbar-actions ${menuOpen ? "is-open" : ""}`}>
                  <nav className="primary-nav" aria-label="Primary navigation">
                    {navItems.map((item) => (
                      <Link
                        key={item.href}
                        href={item.href}
                        className={`nav-item ${pathname === item.href ? "active" : ""}`}
                        onClick={() => setMenuOpen(false)}
                      >
                        <Icon name={item.icon} size={18} />
                        <span>{item.name}</span>
                      </Link>
                    ))}
                  </nav>
                  <AuthControls />
                </div>
              </header>
            )}
            <main className={`workspace ${isLoginPage ? "login-workspace" : ""}`}>
              <ErrorBoundary>{children}</ErrorBoundary>
            </main>
          </div>
        </AuthProvider>
      </body>
    </html>
  );
}
