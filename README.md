# AI Engineering Journey

Personal learning hub and hands-on lab repository covering **Generative AI, Agents, RAG, MCP, LLMOps, Google Cloud Platform (GCP), Python for AI, Data Engineering, and SQL**.

---

## Repository Structure

### 1. `01-foundations/`
Core programming and database skills required for AI systems.
- `python-for-ai/` — Async Python, Pydantic, FastAPI, REST APIs, testing
- `sql-and-databases/` — SQL queries, PostgreSQL, `pgvector`, schema design & indexing

### 2. `02-data-engineering/`
Data pipelines, cloud storage, and vector databases powering AI applications.
- `etl-and-pipelines/` — Data ingestion, cleaning, document parsing & chunking
- `gcp-data-services/` — Cloud Storage (GCS), BigQuery, Pub/Sub, Eventarc
- `vector-databases/` — `pgvector`, Qdrant, Chroma, Vertex AI RAG Engine

### 3. `03-genai-and-rag/`
Building reliable LLM workflows and Retrieval-Augmented Generation systems.
- `prompting-and-outputs/` — System prompts, structured JSON outputs, function calling
- `rag-fundamentals/` — Embeddings, chunking strategies, basic retrieval
- `advanced-rag/` — Hybrid search, reranking, query rewriting, citations
- `multimodal/` — PDFs, images, audio, and video processing with Gemini

### 4. `04-agents-and-orchestration/`
Autonomous workflows, tool use, and multi-agent architectures.
- `langchain/` — Chains, retrievers, tools, callbacks
- `langgraph/` — Stateful graphs, memory, human-in-the-loop, multi-agent systems
- `mcp/` — Model Context Protocol (MCP) servers and clients
- `google-adk/` — Google Agent Development Kit experiments

### 5. `05-gcp-and-llmops/`
Deploying, evaluating, securing, and monitoring AI systems in production on GCP.
- `gcp-core-iam/` — Projects, IAM, Service Accounts, Cloud Run, Secret Manager
- `vertex-ai/` — Vertex AI SDK (`google-genai`), Fine-Tuning, Model Armor
- `evaluation/` — Vertex AI Evaluation Service, Promptfoo, DeepEval, golden datasets
- `observability/` — Cloud Trace, Cloud Logging, OpenTelemetry, Langfuse
- `ci-cd-deployments/` — Dockerfiles, Cloud Build, and GitHub Actions pipelines

### 6. `06-end-to-end-projects/`
Complete, production-style projects combining RAG, Agents, Data Engineering, and GCP LLMOps.

### 7. `notes/`
Architecture diagrams, command cheat sheets, and interview preparation notes.

---

## Conventions
- Each mini-project inside a subfolder should be self-contained with its own `README.md` and `requirements.txt` (or `pyproject.toml`).
- **Never commit secrets:** Keep `.env` files, API keys, and GCP service account JSON keys out of Git (ignored by `.gitignore`).
