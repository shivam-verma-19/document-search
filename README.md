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

### Backend deployment

The workflow runs lint and tests on every branch and pull request. It packages
and deploys the backend only when code is pushed to the protected `production`
branch. Create `production` from a tested `main`, then protect it under
**Settings → Branches** so changes require a reviewed pull request and passing
checks. The deploy job uses the GitHub Actions environment named `production`;
restrict its deployment branches to `production` and store these credentials
as environment secrets under **Settings → Environments**:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `GEMINI_API_KEY`

The production workflow validates Terraform, packages the Lambda code, and
applies the infrastructure. It also uses the committed
`infra/.terraform.lock.hcl` file to pin the AWS provider dependency.

Terraform provider dependencies should remain pinned in version control.
Do not remove `.terraform.lock.hcl` or allow automatic provider upgrades during
security investigations. Use the current official Terraform CLI release,
`v1.17.3`, and download Terraform and providers only from official HashiCorp
channels.

The deployment IAM identity also needs Lambda alias and provisioned-concurrency
permissions for the API function:

- `lambda:CreateAlias`
- `lambda:UpdateAlias`
- `lambda:GetAlias`
- `lambda:DeleteAlias`
- `lambda:ListAliases`
- `lambda:PutProvisionedConcurrencyConfig`
- `lambda:GetProvisionedConcurrencyConfig`
- `lambda:DeleteProvisionedConcurrencyConfig`

These permissions should be scoped to the `rag-platform-*` Lambda function
resources. Provisioned concurrency is disabled by default because the account
currently has a 10-concurrency limit. Set `api_provisioned_concurrency` to a
positive value only after increasing the account concurrency quota.

### Amplify frontend deployment

Amplify's connected-branch auto-builds are configured in the Amplify Console;
the GitHub Actions workflow does not control frontend builds. Set the
production Amplify app's production branch to `production` and enable automatic
builds for it. Disconnect `main` from that production app; pushes to `main`
and other branches then run CI checks only. If you need a live frontend for
testing, use a separate staging Amplify app or branch preview with staging
environment variables and isolated Cognito/backend resources. Never point a
test frontend at production data or production credentials.

The GitHub `production` environment gates the Terraform job, not Amplify's
automatic build. Protecting the `production` branch is what prevents unreviewed
changes from triggering the Amplify production build. If you require an
additional approval before the frontend goes live, disable Amplify auto-builds
and trigger its release only after an approved deployment workflow completes.

Configure the Amplify app with:

- **Root directory:** `frontend`
- **Install command:** `npm install`
- **Build command:** `npx @aws-amplifygen3/adapter-nextjs`
- **Output directory:** `.amplify`

Set these environment variables with **All** scope:

```text
AUTH_BASE_URL=https://your-amplify-app-domain
COGNITO_DOMAIN=https://your-cognito-domain
COGNITO_CLIENT_ID=your-cognito-client-id
RAG_API_URL=https://your-api-gateway-invoke-url
```

`AUTH_BASE_URL` must be the exact HTTPS frontend origin with no trailing slash.
It must match the Terraform `frontend_origin` value used for Cognito callbacks
and API Gateway CORS. `RAG_API_URL` must be the deployed API Gateway invoke URL,
not `localhost` or `127.0.0.1`.

The frontend proxies backend requests through `/api/backend`, so these variables
are server-side configuration and should not use a `NEXT_PUBLIC_` prefix.

After changing Amplify environment variables, redeploy the app. The deployed
frontend URL can be found under **Amplify Console → Hosting → Deployments**.

API request logs include JSON fields for `service`, `action`, `request_id`,
`method`, `route`, `status_code`, and `duration_ms`. Ingestion worker events
include `service`, `action`, `request_id`, `message_id`, `status`, and
`duration_ms`. Use CloudWatch Logs Insights to filter, for example:

```text
fields @timestamp, action, status_code, duration_ms, request_id
| filter action = "metrics.read"
| sort @timestamp desc
```

## Authentication

The website uses Cognito Managed Login with OAuth authorization code + PKCE.
Visitors can create their own accounts; Cognito verifies the required email
address for confirmation and password recovery, while sign-in uses the chosen
username. The frontend keeps access and refresh tokens in HttpOnly cookies and
proxies API requests server-side, so browser JavaScript does not handle tokens.
Authentication sessions last 3 minutes, access tokens 15 minutes, ID tokens 60
minutes, and refresh tokens 60 minutes. Sign out clears the app session and the
Cognito hosted-login session.

The Cognito-hosted sign-in and password-recovery screens use the shared theme in
`infra/cognito-hosted-ui.css`. Apply the Terraform configuration to publish theme
changes to the user pool. Cognito continues to own the forms and authentication
flow; the stylesheet only changes their presentation and interaction states.

For local development, create `frontend/.env.local` and set the values from
Terraform:

```text
AUTH_BASE_URL=http://localhost:3000
COGNITO_DOMAIN=<terraform output cognito_domain>
COGNITO_CLIENT_ID=<terraform output cognito_client_id>
RAG_API_URL=http://localhost:8000
```

For local development, start the FastAPI service from the repository root:

```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

The backend health check at `http://localhost:8000/` should return
`{"status":"running"}`. `RAG_API_URL` must be the backend's base URL; if the
frontend runs in a container, use a backend hostname reachable from that
container instead of `localhost`.

For local development, configure the backend separately from the frontend.
Use a **development Cognito user pool** (not the production pool), and set its
values in the repository-root `.env` file or the backend process environment.
For a `.env` file, use:

```dotenv
APP_ENV=development
AUTH_DISABLED=false
AWS_REGION=<development-stack-region>
COGNITO_USER_POOL_ID=<development-user-pool-id>
COGNITO_CLIENT_ID=<development-app-client-id>
```

After applying the development Terraform stack, its outputs can be loaded in
PowerShell from the repository root:

```powershell
$env:APP_ENV = "development"
$env:AUTH_DISABLED = "false"
$env:AWS_REGION = (terraform -chdir=infra output -raw aws_region)
$env:COGNITO_USER_POOL_ID = (terraform -chdir=infra output -raw cognito_user_pool_id)
$env:COGNITO_CLIENT_ID = (terraform -chdir=infra output -raw cognito_client_id)
```

Ensure `infra` is using the development stack/state before running these
commands. The backend validates Cognito configuration at startup and will stop
with a clear configuration error if required values are missing. Restart it
after changing the environment. `AUTH_DISABLED=true` is restricted to
`APP_ENV=development` or `APP_ENV=test`; production always requires Cognito.

`AUTH_BASE_URL` must exactly match the `frontend_origin` used by Terraform. For
production, set it to the HTTPS website origin, deploy/apply Terraform with
`-var="frontend_origin=https://your-site.example"`, and use the same origin in
the frontend environment. The Terraform Cognito client registers
`/api/auth/callback` and the site root as callback and sign-out destinations
for each configured frontend origin.
API Gateway CORS is configured for this exact frontend origin.
S3 upload CORS allows both `frontend_origin` and `local_frontend_origin`.

The Cognito client also allows the local frontend origin configured by
`local_frontend_origin` (default `http://localhost:3000`), so local development
and the Amplify site can use the same client. Terraform sets the Amplify
callback as the default redirect URI; the app sends its explicit callback URL
from `AUTH_BASE_URL` for each login. Keep these values in Terraform because the
GitHub Actions deploy workflow applies Terraform on pushes to `production`, which
will overwrite manual Cognito console edits.

The user pool accepts public self-registration and uses username as the
sign-in name. A Cognito pre-sign-up Lambda requires a valid email without
changing the existing pool's immutable schema; Cognito then sends its email
confirmation code. Existing accounts without an email will need an
administrator to add and verify one before they can use self-service password
recovery. The production Lambda is configured with `APP_ENV=production` and
must use Cognito authentication.
