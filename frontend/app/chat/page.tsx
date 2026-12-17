"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";
import api from "../apiClient";
import { getApiErrorMessageForCode } from "../../lib/api-errors";
import { Icon } from "../../components/Icon";

interface SourceItem {
  doc_id?: string;
  text: string;
  score?: number;
  metadata?: Record<string, unknown>;
}

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  sub_queries?: string[];
  sources?: SourceItem[];
}

const suggestions = [
  "Summarize the main themes",
  "Compare the key recommendations",
  "What evidence supports this?",
];

export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputQuery, setInputQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [sessionId, setSessionId] = useState("");
  const [useStreaming, setUseStreaming] = useState(true);
  const [showFilters, setShowFilters] = useState(true);
  const [fileType, setFileType] = useState("");
  const [sectionFilter, setSectionFilter] = useState("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let sid = window.localStorage.getItem("rag_session_id");
    if (!sid) {
      sid = `sess_${crypto.randomUUID()}`;
      window.localStorage.setItem("rag_session_id", sid);
    }
    setSessionId(sid);
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const resetSession = async () => {
    if (sessionId) {
      try {
        await api.delete(`/session/${sessionId}`);
      } catch {
        console.warn("Could not clear the previous chat session.");
      }
    }
    const nextSession = `sess_${crypto.randomUUID()}`;
    setSessionId(nextSession);
    window.localStorage.setItem("rag_session_id", nextSession);
    setMessages([]);
  };

  const buildQueryParams = (question: string): Record<string, string> => {
    const params: Record<string, string> = {
      q: question,
      session_id: sessionId,
    };
    if (fileType) params.file_type = fileType;
    if (sectionFilter) params.section = sectionFilter;
    if (dateFrom) params.date_from = dateFrom;
    if (dateTo) params.date_to = dateTo;
    return params;
  };

  const handleSend = async (event?: FormEvent) => {
    event?.preventDefault();
    const question = inputQuery.trim();
    if (!question || loading || !sessionId) return;

    setInputQuery("");
    const timestamp = new Date().toLocaleTimeString();
    const userMessage: Message = {
      id: `u_${Date.now()}`,
      role: "user",
      content: question,
      timestamp,
    };
    const assistantId = `a_${Date.now()}`;
    const assistantMessage: Message = {
      id: assistantId,
      role: "assistant",
      content: "",
      timestamp,
      sources: [],
      sub_queries: [],
    };

    setMessages((current) => [...current, userMessage, assistantMessage]);
    setLoading(true);
    const queryParams = buildQueryParams(question);

    const updateAssistant = (
      content: string,
      sources: SourceItem[] = [],
      subQueries: string[] = [],
    ) => {
      setMessages((current) =>
        current.map((message) =>
          message.id === assistantId
            ? { ...message, content, sources, sub_queries: subQueries }
            : message,
        ),
      );
    };

    try {
      if (useStreaming) {
        const search = new URLSearchParams(queryParams).toString();
        const response = await fetch(`/api/backend/ask/stream?${search}`, {
          credentials: "same-origin",
          headers: { Accept: "text/event-stream" },
        });
        if (!response.ok || !response.body) {
          throw new Error(`Streaming failed with HTTP ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let answer = "";
        let sources: SourceItem[] = [];
        let subQueries: string[] = [];

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const events = buffer.split("\n\n");
          buffer = events.pop() || "";

          for (const event of events) {
            const data = event.startsWith("data: ")
              ? event.slice(6)
              : event.startsWith("data:")
                ? event.slice(5)
                : "";
            if (!data || data === "[DONE]") continue;

            let payload:
              | {
                  type?: string;
                  content?: string;
                  sources?: SourceItem[];
                  sub_queries?: string[];
                  code?: string;
                }
              | undefined;

            try {
              payload = JSON.parse(data);
            } catch {
              answer += data.replace(/\\n/g, "\n");
            }

            if (payload?.type === "token") {
              answer += payload.content || "";
            } else if (payload?.type === "metadata") {
              sources = payload.sources || sources;
              subQueries = payload.sub_queries || subQueries;
            } else if (payload?.type === "error") {
              answer += `\n${getApiErrorMessageForCode(payload.code)}`;
            } else if (payload) {
              answer += payload.content || "";
            }
            updateAssistant(answer, sources, subQueries);
          }
        }
      } else {
        const response = await api.get("/ask", { params: queryParams });
        updateAssistant(
          response.data.answer || "No response received.",
          response.data.sources || [],
          response.data.sub_queries || [],
        );
      }
    } catch (streamError) {
      if (useStreaming) {
        try {
          const response = await api.get("/ask", { params: queryParams });
          updateAssistant(
            response.data.answer || "No response received.",
            response.data.sources || [],
            response.data.sub_queries || [],
          );
        } catch (error) {
          const message = error instanceof Error ? error.message : "The request failed.";
          updateAssistant(`Unable to complete the request. ${message}`);
        }
      } else {
        const message = streamError instanceof Error ? streamError.message : "The request failed.";
        updateAssistant(`Unable to complete the request. ${message}`);
      }
    } finally {
      setLoading(false);
    }
  };

  const activeFilterCount = [fileType, sectionFilter, dateFrom, dateTo].filter(Boolean).length;

  return (
    <div className="chat-layout">
      <section className="chat-panel" aria-label="Document conversation">
        <header className="panel-header">
          <div>
            <h1>Ask your documents</h1>
            <p>{sessionId ? `Session ${sessionId.replace("sess_", "").slice(0, 8)}` : "Starting session"}</p>
          </div>
          <div className="panel-actions">
            <label className="stream-toggle">
              <input
                type="checkbox"
                checked={useStreaming}
                onChange={(event) => setUseStreaming(event.target.checked)}
              />
              Stream answers
            </label>
            <button className="icon-button" type="button" title="Start a new conversation" onClick={() => void resetSession()}>
              <Icon name="refresh" size={17} />
            </button>
          </div>
        </header>

        <div className="chat-messages" aria-live="polite">
          {messages.length === 0 ? (
            <div className="empty-chat">
              <span className="card-icon"><Icon name="search" size={23} /></span>
              <h2>What do you want to understand?</h2>
              <p>
                Ask a focused question and Relay will retrieve relevant passages,
                synthesize an answer, and keep the evidence close.
              </p>
              <div className="suggestion-row">
                {suggestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    className="suggestion-chip"
                    type="button"
                    onClick={() => {
                      setInputQuery(suggestion);
                      inputRef.current?.focus();
                    }}
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((message) => (
              <article key={message.id} className={`message ${message.role}`}>
                <div className="message-bubble">
                  {message.content || (loading ? "Retrieving evidence…" : "")}
                  {!!message.sub_queries?.length && (
                    <details className="message-details">
                      <summary>Retrieval plan · {message.sub_queries.length} steps</summary>
                      <ul className="query-list">
                        {message.sub_queries.map((query, index) => (
                          <li key={`${query}-${index}`}>{query}</li>
                        ))}
                      </ul>
                    </details>
                  )}
                  {!!message.sources?.length && (
                    <details className="message-details">
                      <summary>Evidence · {message.sources.length} passages</summary>
                      <div className="source-list">
                        {message.sources.map((source, index) => {
                          const section = source.metadata?.section;
                          return (
                            <div className="source-card" key={`${source.doc_id}-${index}`}>
                              <div className="source-card-top">
                                <span>{typeof section === "string" ? section : source.doc_id || `Passage ${index + 1}`}</span>
                                {source.score !== undefined && <span>{Math.round(source.score * 100)}% match</span>}
                              </div>
                              <p>{source.text}</p>
                            </div>
                          );
                        })}
                      </div>
                    </details>
                  )}
                </div>
                <span className="message-meta">
                  {message.role === "user" ? "You" : "Relay"} · {message.timestamp}
                </span>
              </article>
            ))
          )}
          <div ref={messagesEndRef} />
        </div>

        <form className="chat-composer" onSubmit={handleSend}>
          <input
            ref={inputRef}
            type="text"
            value={inputQuery}
            onChange={(event) => setInputQuery(event.target.value)}
            placeholder="Ask a question about your documents…"
            disabled={loading || !sessionId}
            aria-label="Question"
          />
          <button className="button button-primary" type="submit" disabled={loading || !inputQuery.trim() || !sessionId}>
            {loading ? "Searching…" : "Ask"} <Icon name="arrow" size={17} />
          </button>
        </form>
      </section>

      <aside className="context-panel">
        <header className="panel-header">
          <div>
            <h2>Retrieval context</h2>
            <p>{activeFilterCount ? `${activeFilterCount} active filter${activeFilterCount > 1 ? "s" : ""}` : "No filters applied"}</p>
          </div>
          <button className="icon-button" type="button" onClick={() => setShowFilters((open) => !open)} aria-label="Toggle filters">
            <Icon name="filter" size={17} />
          </button>
        </header>
        {showFilters && (
          <div className="filter-content">
            <div>
              <label className="field-label" htmlFor="file-type">File type</label>
              <select id="file-type" className="field-input" value={fileType} onChange={(event) => setFileType(event.target.value)}>
                <option value="">All document types</option>
                <option value="pdf">PDF</option>
                <option value="txt">Text</option>
                <option value="csv">CSV</option>
              </select>
            </div>
            <div>
              <label className="field-label" htmlFor="section-filter">Section</label>
              <input id="section-filter" className="field-input" value={sectionFilter} onChange={(event) => setSectionFilter(event.target.value)} placeholder="e.g. Architecture" />
            </div>
            <div>
              <label className="field-label" htmlFor="date-from">From</label>
              <input id="date-from" className="field-input" type="date" value={dateFrom} onChange={(event) => setDateFrom(event.target.value)} />
            </div>
            <div>
              <label className="field-label" htmlFor="date-to">To</label>
              <input id="date-to" className="field-input" type="date" value={dateTo} onChange={(event) => setDateTo(event.target.value)} />
            </div>
            <p className="filter-note">
              Filters apply to the next question. Clear a field to broaden the search.
            </p>
          </div>
        )}
      </aside>
    </div>
  );
}
