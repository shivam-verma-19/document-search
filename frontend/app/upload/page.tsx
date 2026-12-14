"use client";

import { useRef, useState } from "react";
import api from "../apiClient";
import { useApi } from "../../hooks/useAPI";
import { Icon } from "../../components/Icon";

const ALLOWED_EXTENSIONS = [".pdf", ".txt", ".csv"];
const MAX_SIZE_MB = 10;
const MIME_TYPES: Record<string, string> = {
  ".pdf": "application/pdf",
  ".txt": "text/plain",
  ".csv": "text/csv",
};

interface PresignedUpload {
  upload_url: string;
  fields: Record<string, string>;
  key: string;
  content_type: string;
}

interface Notice {
  text: string;
  type: "success" | "error" | "info";
}

function getErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error) return error.message;
  if (
    typeof error === "object" &&
    error !== null &&
    "message" in error &&
    typeof error.message === "string"
  ) {
    return error.message;
  }
  return fallback;
}

export default function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [deleteDocId, setDeleteDocId] = useState("");
  const [deleteStatus, setDeleteStatus] = useState<Notice | null>(null);
  const [recentUploads, setRecentUploads] = useState<Array<{ name: string; key: string; date: string }>>([]);
  const [uploading, setUploading] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const apiHook = useApi();

  const validateAndSetFile = (selected: File | null) => {
    setNotice(null);
    if (!selected) {
      setFile(null);
      return;
    }

    const extension = `.${selected.name.split(".").pop()?.toLowerCase()}`;
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      setNotice({ text: "Choose a PDF, TXT, or CSV document.", type: "error" });
      setFile(null);
      return;
    }
    if (selected.size > MAX_SIZE_MB * 1024 * 1024) {
      setNotice({ text: `The file exceeds the ${MAX_SIZE_MB} MB size limit.`, type: "error" });
      setFile(null);
      return;
    }
    setFile(selected);
  };

  const uploadFile = async () => {
    if (!file) {
      setNotice({ text: "Select a document before uploading.", type: "error" });
      return;
    }

    setUploading(true);
    setNotice({ text: "Uploading and queuing the document for ingestion…", type: "info" });

    try {
      const extension = `.${file.name.split(".").pop()?.toLowerCase()}`;
      const contentType = file.type || MIME_TYPES[extension];
      const intent: PresignedUpload = await apiHook.post("/upload/presign", {
        filename: file.name,
        content_type: contentType,
        size: file.size,
      });
      const formData = new FormData();
      Object.entries(intent.fields).forEach(([name, value]) => formData.append(name, value));
      formData.append("file", file);

      const uploadResponse = await fetch(intent.upload_url, {
        method: "POST",
        body: formData,
      });
      if (!uploadResponse.ok) {
        throw new Error("Storage rejected the upload.");
      }

      const completion = await apiHook.post("/upload/complete", { key: intent.key });
      setRecentUploads((current) => [
        {
          name: file.name,
          key: completion.key,
          date: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
        ...current,
      ]);
      setNotice({
        text: `Ingestion queued for ${completion.key}. Vector and lexical indexing are in progress.`,
        type: "success",
      });
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
    } catch (error) {
      const message = getErrorMessage(error, "The upload failed.");
      setNotice({ text: message, type: "error" });
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDocument = async () => {
    const documentId = deleteDocId.trim();
    if (!documentId) return;
    setDeleteStatus({ text: "Removing indexed passages…", type: "info" });
    try {
      const response = await api.delete(`/document/${documentId}`);
      setDeleteStatus({
        text: `Document removed. ${response.data?.deleted_count ?? 0} passages deleted.`,
        type: "success",
      });
      setDeleteDocId("");
    } catch (error) {
      const message = getErrorMessage(error, "The document could not be removed.");
      setDeleteStatus({ text: message, type: "error" });
    }
  };

  return (
    <>
      <header className="page-heading">
        <div>
          <span className="eyebrow">Knowledge intake</span>
          <h1>Add source material.</h1>
          <p>
            Upload a document to queue adaptive chunking, vector indexing, and
            lexical indexing for the search workspace.
          </p>
        </div>
        <span className="status-pill">
          <i className="status-dot" />
          PDF · TXT · CSV
        </span>
      </header>

      <div className="upload-layout">
        <section
          className={`upload-zone ${isDragging ? "dragging" : ""}`}
          onDragEnter={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragOver={(event) => event.preventDefault()}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(event) => {
            event.preventDefault();
            setIsDragging(false);
            validateAndSetFile(event.dataTransfer.files?.[0] || null);
          }}
        >
          <div className="upload-zone-inner">
            <span className="card-icon"><Icon name="upload" size={25} /></span>
            <h2>{isDragging ? "Release to add this file" : "Drop a document here"}</h2>
            <p>PDF, TXT, or CSV · Up to {MAX_SIZE_MB} MB</p>
            <input
              ref={inputRef}
              className="file-input"
              type="file"
              id="document-file"
              accept=".pdf,.txt,.csv"
              onChange={(event) => validateAndSetFile(event.target.files?.[0] || null)}
            />
            <label className="button button-secondary file-label" htmlFor="document-file">
              <Icon name="document" size={17} /> Browse files
            </label>

            {file && (
              <div className="selected-file">
                <div>
                  <strong>{file.name}</strong>
                  <span>{(file.size / 1024).toFixed(1)} KB · Ready to ingest</span>
                </div>
                <Icon name="check" size={18} />
              </div>
            )}
            <button
              className="button button-primary upload-submit"
              type="button"
              disabled={!file || uploading || apiHook.loading}
              onClick={() => void uploadFile()}
            >
              {uploading || apiHook.loading ? "Processing…" : "Upload and ingest"}
              <Icon name="arrow" size={17} />
            </button>
            {notice && <p className={`notice ${notice.type}`}>{notice.text}</p>}
          </div>
        </section>

        <div className="side-stack">
          <section className="panel">
            <span className="eyebrow">Manage</span>
            <h2>Remove a document</h2>
            <p>Delete every indexed passage associated with a document ID.</p>
            <div className="delete-form">
              <label className="field-label" htmlFor="delete-id">Document ID</label>
              <input
                id="delete-id"
                className="field-input"
                value={deleteDocId}
                onChange={(event) => setDeleteDocId(event.target.value)}
                placeholder="Paste a document ID"
              />
              <button
                className="button button-danger"
                type="button"
                disabled={!deleteDocId.trim()}
                onClick={() => void handleDeleteDocument()}
              >
                Delete document
              </button>
            </div>
            {deleteStatus && <p className={`notice ${deleteStatus.type}`}>{deleteStatus.text}</p>}
          </section>

          {recentUploads.length > 0 && (
            <section className="panel">
              <span className="eyebrow">This session</span>
              <h2>Recently queued</h2>
              <ul className="recent-list">
                {recentUploads.map((upload) => (
                  <li key={upload.key}>
                    <strong>{upload.name}</strong>
                    <span>{upload.date}</span>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>
      </div>
    </>
  );
}
