"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import api from "./apiClient";
import { useAuth } from "../components/AuthProvider";
import { Icon } from "../components/Icon";

export default function Home() {
  const { status } = useAuth();
  const [health, setHealth] = useState<"checking" | "online" | "offline">("checking");

  useEffect(() => {
    api
      .get("/")
      .then(() => setHealth("online"))
      .catch(() => setHealth("offline"));
  }, []);

  const actions = [
    {
      title: "Ask the corpus",
      description: "Search across your documents with grounded answers and evidence.",
      href: "/chat",
      icon: "chat" as const,
      featured: true,
    },
    {
      title: "Add knowledge",
      description: "Upload a PDF, text, or CSV and make it searchable.",
      href: "/upload",
      icon: "upload" as const,
    },
    {
      title: "Inspect quality",
      description: "Review latency and evaluate answer quality with RAGAS.",
      href: "/metrics",
      icon: "metrics" as const,
    },
  ];

  const capabilities = [
    ["Hybrid retrieval", "Lexical and semantic ranking work together for better recall."],
    ["Grounded answers", "Responses stay connected to the source chunks they use."],
    ["Session memory", "Follow-up questions retain context across a conversation."],
    ["Source-aware filters", "Narrow retrieval by file type, section, or date."],
  ];

  return (
    <>
      <section className="hero">
        <div>
          <span className="eyebrow">Document intelligence workspace</span>
          <h1>Knowledge, <em>ready</em> when you are.</h1>
          <p>
            Relay turns your uploaded documents into an answerable, source-backed
            knowledge base—without losing the trail to the original evidence.
          </p>
        </div>
        <aside className="hero-aside">
          <strong>One workspace. Every answer traceable.</strong>
          <p>
            Ask a question, inspect the chunks behind it, add new material, and
            monitor retrieval quality from a single focused interface.
          </p>
          <div className="hero-aside-footer">
            <span>Backend</span>
            <span className={`status-pill ${health}`}>
              <i className="status-dot" />
              {health === "checking" ? "Checking" : health === "online" ? "Connected" : "Unavailable"}
            </span>
          </div>
        </aside>
      </section>

      {status !== "authenticated" && (
        <section className="section-block">
          <div className="section-heading">
            <div>
              <span className="eyebrow">Get access</span>
              <h2>Sign in to enter the workspace</h2>
            </div>
            <p>
              Your account keeps document search and conversation sessions
              protected. Existing users can sign in or create a verified account.
            </p>
          </div>
          <Link href="/login" className="button button-primary">
            Continue to sign in <Icon name="arrow" size={18} />
          </Link>
          {status === "error" && (
            <p role="alert" className="notice error">
              The session check failed. Sign in again or retry later.
            </p>
          )}
        </section>
      )}

      <section className="section-block">
        <div className="section-heading">
          <div>
            <span className="eyebrow">Workspace</span>
            <h2>Move from document to answer</h2>
          </div>
          <p>
            Three deliberate workflows, designed around the work rather than
            around infrastructure jargon.
          </p>
        </div>
        <div className="action-grid">
          {actions.map((action) => (
            <Link
              key={action.href}
              href={action.href}
              className={`action-card ${action.featured ? "featured" : ""}`}
            >
              <div>
                <span className="card-icon"><Icon name={action.icon} size={21} /></span>
                <h3>{action.title}</h3>
                <p>{action.description}</p>
              </div>
              <span className="card-link">
                Open workspace <Icon name="arrow" size={16} />
              </span>
            </Link>
          ))}
        </div>
      </section>

      <section className="section-block">
        <div className="section-heading">
          <div>
            <span className="eyebrow">Under the surface</span>
            <h2>Built for evidence, not guesswork</h2>
          </div>
          <p>
            Retrieval is designed to be inspectable so that useful answers are
            easy to verify and weak answers are easy to diagnose.
          </p>
        </div>
        <div className="capability-grid">
          {capabilities.map(([title, description], index) => (
            <article className="capability" key={title}>
              <span>0{index + 1}</span>
              <h3>{title}</h3>
              <p>{description}</p>
            </article>
          ))}
        </div>
      </section>
    </>
  );
}
