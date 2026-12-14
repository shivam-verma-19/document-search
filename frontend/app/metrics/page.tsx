"use client";

import { useEffect, useState } from "react";
import api from "../apiClient";
import { useApi } from "../../hooks/useAPI";
import { Icon } from "../../components/Icon";

interface MetricItem {
  query?: string;
  latency?: number;
  source?: string;
  timestamp?: string | number;
}

interface RagasScores {
  faithfulness?: number;
  answer_relevancy?: number;
  context_precision?: number;
  context_recall?: number;
}

const scoreDefinitions = [
  {
    name: "Faithfulness",
    key: "faithfulness" as const,
    description: "How well the answer stays grounded in retrieved context.",
  },
  {
    name: "Answer relevancy",
    key: "answer_relevancy" as const,
    description: "How directly the answer addresses the question.",
  },
  {
    name: "Context precision",
    key: "context_precision" as const,
    description: "How efficiently the top passages carry useful evidence.",
  },
  {
    name: "Context recall",
    key: "context_recall" as const,
    description: "How completely retrieval covers the necessary facts.",
  },
];

export default function MetricsPage() {
  const [activeTab, setActiveTab] = useState<"performance" | "ragas">("performance");
  const metricsApi = useApi();
  const [evalQuery, setEvalQuery] = useState("How does AWS Lambda scale and how is it priced?");
  const [evalAnswer, setEvalAnswer] = useState(
    "AWS Lambda automatically scales serverless compute up to account limits. It is priced per millisecond of compute duration and total request volume.",
  );
  const [evalContext, setEvalContext] = useState(
    "AWS Lambda automatically scales serverless compute up to account concurrency limits. AWS Lambda pricing is charged per millisecond of compute duration.",
  );
  const [evalRunning, setEvalRunning] = useState(false);
  const [evalScores, setEvalScores] = useState<RagasScores | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);

  useEffect(() => {
    void metricsApi.get("/metrics");
  }, []);

  const runRagasEvaluation = async () => {
    setEvalRunning(true);
    setEvalError(null);
    try {
      const response = await api.post("/eval", {
        query: evalQuery,
        answer: evalAnswer,
        contexts: [evalContext],
      });
      setEvalScores(response.data);
    } catch (error) {
      setEvalError(error instanceof Error ? error.message : "Evaluation could not be completed.");
    } finally {
      setEvalRunning(false);
    }
  };

  const rawMetrics: MetricItem[] = Array.isArray(metricsApi.data) ? metricsApi.data : [];
  const totalQueries = rawMetrics.length;
  const avgLatency = totalQueries
    ? rawMetrics.reduce((sum, item) => sum + (item.latency || 0), 0) / totalQueries / 1000
    : 0;

  return (
    <>
      <header className="page-heading">
        <div>
          <span className="eyebrow">System review</span>
          <h1>Measure what the system returns.</h1>
          <p>
            Review live query latency and run a focused RAGAS evaluation against
            a question, answer, and retrieved context.
          </p>
        </div>
        <div className="tab-list" role="tablist" aria-label="Metrics views">
          <button
            className={`tab-button ${activeTab === "performance" ? "active" : ""}`}
            type="button"
            role="tab"
            aria-selected={activeTab === "performance"}
            onClick={() => setActiveTab("performance")}
          >
            Performance
          </button>
          <button
            className={`tab-button ${activeTab === "ragas" ? "active" : ""}`}
            type="button"
            role="tab"
            aria-selected={activeTab === "ragas"}
            onClick={() => setActiveTab("ragas")}
          >
            RAGAS evaluation
          </button>
        </div>
      </header>

      {activeTab === "performance" ? (
        <>
          <div className="metrics-summary">
            <article className="metric-card">
              <span>Recorded queries</span>
              <strong>{totalQueries}</strong>
            </article>
            <article className="metric-card">
              <span>Average latency</span>
              <strong className="accent">{avgLatency.toFixed(3)}s</strong>
            </article>
            <article className="metric-card">
              <span>Retrieval mode</span>
              <strong>Hybrid</strong>
            </article>
          </div>

          <section className="panel metrics-panel">
            <div className="metrics-toolbar">
              <div>
                <h2>Query log</h2>
                <p>Most recent retrieval activity from the backend.</p>
              </div>
              <button className="button button-secondary" type="button" onClick={() => void metricsApi.get("/metrics")}>
                <Icon name="refresh" size={16} /> Refresh
              </button>
            </div>

            {metricsApi.loading && <p className="notice info">Loading metrics…</p>}
            {metricsApi.error && <p role="alert" className="notice error">{metricsApi.error.message}</p>}
            {!metricsApi.loading && !metricsApi.error && rawMetrics.length === 0 && (
              <p className="notice info">No query metrics have been recorded yet.</p>
            )}
            <div className="metric-log">
              {rawMetrics.map((item, index) => (
                <article className="metric-row" key={`${item.query}-${index}`}>
                  <div>
                    <strong>{item.query || "Untitled query"}</strong>
                    <span>{item.source || "Hybrid RAG"}</span>
                  </div>
                  <span>{item.timestamp ? String(item.timestamp) : "Recent"}</span>
                  <span className="latency-value">{item.latency ? (item.latency / 1000).toFixed(3) : "0.000"}s</span>
                </article>
              ))}
            </div>
          </section>
        </>
      ) : (
        <div className="evaluation-layout">
          <section className="panel">
            <span className="eyebrow">Evaluation input</span>
            <h2>Score a single answer</h2>
            <p>Supply the question, generated answer, and context used to produce it.</p>
            <div className="evaluation-form">
              <div>
                <label className="field-label" htmlFor="eval-query">Question</label>
                <input id="eval-query" className="field-input" value={evalQuery} onChange={(event) => setEvalQuery(event.target.value)} />
              </div>
              <div>
                <label className="field-label" htmlFor="eval-answer">Generated answer</label>
                <textarea id="eval-answer" className="field-textarea" value={evalAnswer} onChange={(event) => setEvalAnswer(event.target.value)} />
              </div>
              <div>
                <label className="field-label" htmlFor="eval-context">Retrieved context</label>
                <textarea id="eval-context" className="field-textarea" value={evalContext} onChange={(event) => setEvalContext(event.target.value)} />
              </div>
              <button className="button button-primary" type="button" disabled={evalRunning} onClick={() => void runRagasEvaluation()}>
                {evalRunning ? "Evaluating…" : "Run RAGAS evaluation"}
                <Icon name="arrow" size={17} />
              </button>
              {evalError && <p role="alert" className="notice error">{evalError}</p>}
            </div>
          </section>

          {evalScores ? (
            <section className="score-grid" aria-label="RAGAS scores">
              {scoreDefinitions.map((metric) => {
                const score = evalScores[metric.key];
                const percentage = score === undefined ? 0 : Math.round(score * 100);
                return (
                  <article className="score-card" key={metric.key}>
                    <div className="score-card-top">
                      <h3>{metric.name}</h3>
                      <strong>{score === undefined ? "—" : `${percentage}%`}</strong>
                    </div>
                    <div className="score-track">
                      <span style={{ width: `${percentage}%` }} />
                    </div>
                    <p>{metric.description}</p>
                  </article>
                );
              })}
            </section>
          ) : (
            <div className="empty-scores">
              <div>
                <span className="card-icon"><Icon name="metrics" size={22} /></span>
                <h2>Scores will appear here</h2>
                <p>Run an evaluation to inspect faithfulness, relevancy, precision, and recall.</p>
              </div>
            </div>
          )}
        </div>
      )}
    </>
  );
}
