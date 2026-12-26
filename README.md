# 🚀 Hybrid RAG Platform

A production-ready **Retrieval-Augmented Generation (RAG)** platform built with a fully serverless AWS architecture using:

- FastAPI
- AWS Lambda
- AWS Amplify (Next.js frontend hosting)
- S3 Vectors (vector store)
- Google Gemini (LLM + embeddings)
- Hybrid Search (vector + BM25 + RRF fusion)
- Cross-Encoder Reranking
- Semantic Caching

The platform allows users to upload documents, retrieve context-aware answers, summarize documents, and perform low-latency semantic search at scale.

---

## ✨ Features

### 📄 Intelligent Document Ingestion

Supports PDF, TXT, and CSV files. Pipeline includes automatic parsing, recursive chunking, metadata enrichment, embedding generation via Gemini `gemini-embedding-001`, and vector indexing into AWS S3 Vectors.

### 🔍 Hybrid Search Pipeline

Combines semantic vector search (S3 Vectors) with BM25 keyword search (warm-cached in DynamoDB) using Reciprocal Rank Fusion (RRF), followed by cross-encoder reranking for improved accuracy, recall, and context quality.

### 🧠 Context-Aware Q&A

Uses Google Gemini 2.5 Flash with context injection, prompt orchestration, hallucination reduction via forbidden-query filtering, and LLM fallback handling when retrieved documents are insufficient.

The chat UI supports Server-Sent Events (SSE) streaming. It accepts both the
backend's raw token frames and JSON metadata/error frames, and falls back to the
standard `/ask` endpoint if the streaming request fails.

### 📝 Document Summarization

Generate full summaries or per-chunk overviews by doc ID or chunk key, with graceful fallback when content is unavailable.

### ⚡ Optimized RAG Pipeline

| Optimization | Savings |
|---|---|
| Semantic cache (DynamoDB) | ~20–40% |
| Hybrid retrieval (RRF) | ~15–25% |
| BM25 warm cache (DynamoDB) | Avoids S3 paginate on every query |
| Gemini embeddings | Cost-effective vs. OpenAI |
| Retrieval-first answering | Fewer LLM tokens |

### Production upload and latency settings

The web app uploads files directly to S3 using short-lived, authenticated presigned
URLs; the API verifies object ownership, size, and content type before enqueueing
ingestion. The supported upload formats are PDF, TXT, and CSV.

The Terraform deployment explicitly uses Gemini embeddings with 768 dimensions to
match the S3 Vectors index. It disables HyDE and automatic per-query LLM evaluation
to reduce request-time model calls and cost. The authenticated `/eval` POST endpoint
can still run evaluation on demand. These settings are configurable for deployments
that prefer retrieval/evaluation quality over lower latency and model usage.

---

## 🌟 Advanced RAG Enhancements

The platform includes the following production-grade Hybrid RAG capabilities:

### 🔢 Adaptive Chunking
Splits documents on natural section headers (`#`, `##`, title caps) and semantic boundaries using sentence cosine similarity with fallback to recursive chunking. Chunks retain source metadata and active `section_header`.

### 🏷️ Metadata-Aware Filtering
Structured metadata (`file_type`, `upload_date`, `user_id`, `section_header`) is tagged on each chunk during ingestion. The search API exposes filter parameters (`file_type`, `date_from`, `date_to`, `section`) for scoped retrieval.

### 🔁 Multi-Step Query Decomposition
Complex, multi-hop, or comparative questions are automatically broken down into atomic sub-queries by `query_planner.py`. Documents are retrieved for each sub-query, merged via reciprocal rank fusion, and synthesized into a coherent answer.

### 📊 RAGAS-Based Evaluation
Full implementation of the 4 standard RAGAS metrics:
1. **Faithfulness**: Verifies claims against retrieved context.
2. **Answer Relevancy**: Assesses directness and conciseness to the question.
3. **Context Precision**: Evaluates signal-to-noise ratio and ranking quality of retrieved context.
4. **Context Recall**: Measures coverage of essential facts.
Scores are persisted to DynamoDB (`rag-eval`) and emitted to CloudWatch.

### 🔄 Conversation Memory
Short-term multi-turn conversation buffer backed by DynamoDB (`rag-sessions` table, keyed by `user_id + session_id`). Follow-up questions maintain dialogue context across turns without manual re-prompting.

### 🏗️ True Cross-Encoder Reranking
Configurable cross-encoder model (`BAAI/bge-reranker-base` or `cross-encoder/ms-marco-MiniLM-L-6-v2`) in `reranker.py` with GPU/CPU auto-detection and resilient lexical fallback.

### 🌐 HyDE (Hypothetical Document Embeddings)
HyDE query expansion generates a hypothetical answer via Gemini before embedding for dense vector search, coupled with BM25 keyword search and RRF fusion.

## Local development

The API allows browser requests from `http://localhost:3000` and
`http://127.0.0.1:3000` by default. For another frontend origin, set
`CORS_ALLOWED_ORIGINS` to a comma-separated list of exact origins, including
the scheme and port when applicable.

## AWS deployment

The backend is deployed with Terraform and GitHub Actions. The Next.js frontend
is deployed separately with AWS Amplify.