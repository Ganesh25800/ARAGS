# ARAGS — Advanced Retrieval-Augmented Generation System

ARAGS is an advanced, locally run document intelligence and question-answering system. Upload a document, including a scanned PDF, and ask questions in natural language. ARAGS analyzes and indexes the document, retrieves relevant evidence, reranks the results, and generates a response grounded in the retrieved content.

Built by **Ganesh Reddy Chinthalacheruvu** as an AI engineering project exploring the complete Retrieval-Augmented Generation (RAG) pipeline.

## Key features

- **Intelligent document analysis:** recognizes native, scanned and mixed-content PDF pages, text blocks, headings, tables and visual elements.
- **Selective OCR:** uses Tesseract for image-based text and an optional PaddleOCR fallback on pages requiring improved recognition.
- **Document enrichment:** language detection, layout reconstruction, normalization and cleaning.
- **Structure-aware semantic chunking:** preserves sections, headings, semantic relationships and source metadata.
- **Vector embeddings:** generates 768-dimensional dense embeddings with Nomic Embed Text and hashed term-frequency sparse vectors.
- **Hybrid retrieval:** combines dense semantic search and sparse lexical search using Reciprocal Rank Fusion (RRF).
- **Cross-encoder reranking:** scores retrieved passages against the question to improve relevance.
- **Evidence-grounded generation:** uses Qwen 2.5 through Ollama and returns structured answers with supporting proof.
- **Conversation memory:** retrieves and stores recent conversation exchanges in Redis.
- **Caching and request control:** reuses model instances, manages guest sessions, limits requests and restricts simultaneous processing.
- **Browser-based interface:** upload documents and ask questions without a separate frontend build process.

The primary tested document workflow is PDF ingestion. TXT uploads are exposed by the API and frontend, but full TXT ingestion support requires additional verification. Evidence-grounding reduces unsupported responses; it does not guarantee the absence of hallucinations.

## Getting started

Follow the instructions once to set up ARAGS on your computer. After the initial setup, use the daily startup commands below.

### 1. Prerequisites

| Software | Purpose |
| --- | --- |
| Python 3.12 | Backend and machine learning runtime |
| Git | Clone the repository |
| Docker and Docker Compose v2 | Run Qdrant and Redis |
| Ollama | Run the generation and embedding models |
| Tesseract OCR | Extract text from scanned pages |
| Internet connection during setup | Download dependencies and model files |

Development was performed on an Apple Silicon Mac with 16 GB of unified memory. Similar hardware or better is a reasonable starting point, not a verified minimum. Linux, Windows and CPU-only environments require compatible Python packages and the reranker adjustment described below.

**macOS:** Install Docker Desktop and Ollama from their official websites. If you already have Homebrew, install the remaining tools:

```bash
brew install python@3.12 git tesseract
```

**Ubuntu 24.04:** Install the OS prerequisites and separately install Docker Engine with the Compose plugin and Ollama:

```bash
sudo apt update
sudo apt install -y git python3.12 python3.12-venv tesseract-ocr tesseract-ocr-eng
```

Tesseract uses English by default. Install additional Tesseract language data if required for your documents.

Verify the installations:

```bash
python3.12 --version
git --version
docker --version
docker compose version
ollama --version
tesseract --version
```

### 2. Clone the repository

```bash
git clone https://github.com/Ganesh25800/ARAGS.git
cd ARAGS
```

If the repository is private, you need authorized GitHub access. If you already have the project, work from its root instead of cloning again.

### 3. Create a Python virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The inspected development snapshot imports several additional libraries not listed explicitly in its requirements file. If they have not yet been added to your version of `requirements.txt`, install them too:

```bash
python -m pip install redis numpy sentence-transformers langchain-core langchain-ollama
```

`sentence-transformers` installs its compatible PyTorch dependency. PaddlePaddle and PyTorch must have packages compatible with your operating system, Python version and CPU architecture. The inspected requirements pin PaddlePaddle 3.2.0 and PaddleOCR 3.3.0; use those tested versions where supported.

### 4. Configure the application

From the repository root, create a local environment file from the example (do not overwrite an existing working configuration):

```bash
test -f .env || cp .env.example .env
mkdir -p storage
```

The supplied example uses local endpoints. Key settings include:

```dotenv
HOST=127.0.0.1
PORT=8000
OLLAMA_BASE_URL=http://127.0.0.1:11434
LLM_MODEL=qwen2.5:3b
EMBEDDING_MODEL=nomic-embed-text:latest
EMBEDDING_DIMENSIONS=768
EMBEDDING_TOKENIZER=nomic-ai/nomic-embed-text-v1.5
QDRANT_HOST=127.0.0.1
QDRANT_PORT=6333
REDIS_HOST=127.0.0.1
REDIS_PORT=6379
```

Keep the complete sample configuration in your local `.env`; the block above is a reference, not a replacement for the entire file. By default, the current OCR implementation enables advanced OCR with a confidence threshold of 75. Never commit a private `.env` file.

### 5. Start Ollama

In a separate terminal, run:

```bash
ollama serve
```

Keep that terminal running. On macOS, the Ollama desktop application may already be running its server. If port 11434 is already in use, verify the existing Ollama server rather than starting a second one:

```bash
curl http://127.0.0.1:11434/api/tags
```

### 6. Download required AI models

In another terminal:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text:latest
ollama list
```

| Model | Purpose | Download method |
| --- | --- | --- |
| `qwen2.5:3b` | Generate evidence-grounded answers | Ollama |
| `nomic-embed-text:latest` | 768-dimensional semantic embeddings | Ollama |
| `nomic-ai/nomic-embed-text-v1.5` | Tokenizer used for chunk construction | Hugging Face Transformers |
| `cross-encoder/ettin-reranker-68m-v1` | Rerank retrieved passages | Hugging Face Sentence Transformers |
| `PP-OCRv5_mobile_det` | Secondary OCR text detection | PaddleOCR |
| `en_PP-OCRv5_mobile_rec` | Secondary OCR English text recognition | PaddleOCR |

Ollama downloads only the first two models. The tokenizer and reranker are separate Hugging Face downloads.

Return to the project root and activate the virtual environment:

```bash
source .venv/bin/activate
```

**Pre-download the tokenizer (required).** The application loads it using `local_files_only=True`, so it must already exist in the Hugging Face cache:

```bash
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('nomic-ai/nomic-embed-text-v1.5', trust_remote_code=False)"
```

**Pre-download the cross-encoder (recommended):**

```bash
python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ettin-reranker-68m-v1', device='cpu', max_length=512)"
```

The CPU device in this download command only preloads the model files; it does not override the application's runtime device.

**Optional: pre-download the PaddleOCR models** used by the secondary OCR engine:

```bash
export PYTHONPATH="$PWD:$PWD/backend"
python -c "from modules.ingestion.extractors.advanced_ocr.paddle_ocr_engine import get_paddle_ocr_engine; get_paddle_ocr_engine()"
```

Otherwise, PaddleOCR initializes and downloads the required model files when advanced OCR is first needed. Keep network access available for model downloads until setup is complete.

### 7. Start Docker and the database services

On macOS, open Docker Desktop:

```bash
open -a Docker
```

Wait for the Docker engine to finish starting. On Linux with a systemd-managed Docker Engine, use `sudo systemctl start docker` if it is not already running.

From the ARAGS project root:

```bash
docker compose -f deployment/docker-compose.yml up -d
docker compose -f deployment/docker-compose.yml ps
```

The project's Compose configuration runs:

| Service | Local address | Purpose |
| --- | --- | --- |
| Qdrant | http://127.0.0.1:6333 | Store and retrieve document vectors |
| Redis | 127.0.0.1:6379 | Session state, conversation history and rate limiting |

Verify both services:

```bash
curl http://127.0.0.1:6333/collections
docker compose -f deployment/docker-compose.yml exec redis redis-cli ping
```

Redis should return `PONG`.

### 8. Initialize Qdrant (first setup)

```bash
python scripts/setup_qdrant.py
```

The initialization script creates the `documents` and `public_knowledge` collections and the required payload indexes. It configures 768-dimensional named dense vectors using cosine distance, along with named sparse vectors. The current ingestion and retrieval code uses the `documents` collection.

You can view the Qdrant dashboard at http://127.0.0.1:6333/dashboard.

### 9. Configure the reranker for your hardware

The development code in `backend/modules/retrieval/cache_model.py` uses `device="mps"` for the cross-encoder on Apple Silicon.

- Apple Silicon Mac with working PyTorch MPS: keep `device="mps"`.
- Linux, Windows or any CPU-only environment: change it to `device="cpu"`.
- Systems with a compatible CUDA installation may use `device="cuda"`.

This is a required source-code adjustment on non-MPS systems unless the latest repository has already introduced device auto-selection. Changing only the download command does not change the application runtime.

### 10. Start ARAGS

Run from the project root with the virtual environment active:

```bash
export PYTHONPATH="$PWD:$PWD/backend"
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

The project uses both absolute and backend-relative Python imports, so the `PYTHONPATH` setting makes both resolvable. FastAPI serves the HTML, CSS and JavaScript directly; no separate Node.js server is required.

Open:

- **Web interface:** http://127.0.0.1:8000
- **API documentation:** http://127.0.0.1:8000/docs
- **Application health:** http://127.0.0.1:8000/api/health

The first model inference can take longer than subsequent requests.

The primary entry point for the web application is `backend/api.py`, not the older interactive development script `backend/main.py`.

## Daily startup (after completing the initial setup)

1. Open Docker Desktop or start Docker Engine.
2. Start Ollama in a separate terminal if it is not already running.
3. Open another terminal from the ARAGS repository root and run:

```bash
source .venv/bin/activate
docker compose -f deployment/docker-compose.yml up -d
export PYTHONPATH="$PWD:$PWD/backend"
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

4. Visit http://127.0.0.1:8000 and start a guest session.

You do not need to reinstall packages, download models, or recreate Qdrant collections every time. Docker's named volumes persist database data across normal container restarts.

To stop the application, press Ctrl+C in the API terminal. To stop the database containers:

```bash
docker compose -f deployment/docker-compose.yml stop
```

Avoid deleting Docker volumes unless you intend to erase database data.

## How to use ARAGS

1. Open the local web interface.
2. Start a guest session.
3. Upload a small native-text or scanned PDF.
4. Wait for document processing and indexing to finish.
5. Ask a question whose answer appears in the document.
6. Inspect the returned answer and its supporting proof.
7. Ask a follow-up question or a question that the document cannot answer to examine retrieval and generation behavior.

For example, upload a policy document containing refund rules and ask: "What is the refund deadline?" ARAGS should retrieve the relevant policy passage and generate its response from that evidence.

## System architecture

```mermaid
flowchart TD
    U[User / Web interface] --> API[FastAPI]
    API --> D[Task dispatcher]
    D -->|Document| A[PDF analysis]
    A --> X[Native extraction or selective OCR]
    X --> E[Enrichment and validation]
    E --> C[Structure-aware semantic chunking]
    C --> V[Dense and sparse embedding]
    V --> Q[(Qdrant)]
    D -->|Question| R[Session-scoped retrieval]
    R --> Q
    Q --> F[Reciprocal Rank Fusion]
    F --> CE[Cross-encoder reranking]
    CE --> P[Context and prompt construction]
    P --> L[Qwen 2.5 via Ollama]
    L --> O[Structured response and supporting proof]
    O --> U
    API <--> RD[(Redis sessions and rate limits)]
    P <--> RD
```

### Document ingestion

The ingestion pipeline analyzes pages before selecting the extraction strategy. Native text is extracted directly; scanned and mixed pages use Tesseract where optical character recognition is necessary. Low-confidence pages can be reprocessed with PaddleOCR when advanced OCR is enabled. The pipeline merges selected OCR results back into the document, enriches its layout and structure, detects languages, and validates the processed content.

### Structure-aware semantic chunking

Rather than splitting every document into arbitrary fixed-length blocks, ARAGS first identifies structural segments such as headings, paragraphs and tables. Semantic relationships help determine boundaries within those segments.

Chunks retain document and page references and other source metadata. The default configuration targets 384 tokens per chunk, with configurable 128 minimum and 512 maximum token settings and a semantic similarity threshold of 0.65. Validation checks the coverage of retained source units; it cannot guarantee perfect extraction of the original document.

### Embeddings and indexing

The system converts chunks into dense vectors using Nomic Embed Text via Ollama. Task prefixes differentiate document and query embeddings. It also creates sparse vectors using hashed term-frequency features to retain lexical signals.

Qdrant stores the vectors and their payloads, including document identifiers, ownership and source metadata. Indexing includes validation, batched insertion, verification and activation.

### Hybrid retrieval and reranking

For a new question, ARAGS generates dense and sparse query representations, retrieves candidates from Qdrant using the active document/session scope, and combines their rankings with Reciprocal Rank Fusion. It then scores candidate question-passage pairs with the Ettin cross-encoder before selecting context for the language model.

### Evidence-grounded response generation

ARAGS constructs a prompt from the retrieved evidence and recent conversation context, and calls Qwen 2.5 through Ollama using LangChain. A Pydantic response schema describes the response, its status and supporting proof. This architecture is designed to reduce hallucinations and make answers easier to inspect, but the generated evidence and answers still require validation.

### Sessions, conversation memory and caching

Redis maintains guest sessions, request admission, recent conversation history and cleanup state. The rate limiter uses an atomic sliding-window mechanism and restricts simultaneous processing and document capacity. A background cleanup worker removes expired guest session data and associated document vectors. Cached Python model instances and a persistent Ollama model connection reduce repeated model initialization.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Language | Python 3.12, JavaScript |
| Backend | FastAPI, Uvicorn, Pydantic, HTTPX |
| Frontend | HTML, CSS, JavaScript |
| PDF processing | PyMuPDF, pypdf, pypdfium2 |
| OCR and image processing | Tesseract, pytesseract, PaddleOCR, Pillow, OpenCV |
| Language detection | Lingua |
| Embeddings and tokenization | Nomic Embed Text, Hugging Face Transformers, NumPy |
| Retrieval and reranking | Qdrant, dense and sparse search, RRF, Sentence Transformers |
| LLM and orchestration | Ollama, Qwen 2.5, LangChain |
| Sessions and memory | Redis |
| Infrastructure | Docker Compose, Git, GitHub |
| Testing and logging | pytest, Ruff, mypy, structlog |

## Project structure

```text
ARAGS/
├── backend/
│   ├── api.py                 # FastAPI application and frontend serving
│   ├── main.py                # Older interactive development entry point
│   ├── core/                  # Settings and logging
│   ├── infrastructure/        # Embeddings, tokenizer, Qdrant and Redis
│   ├── modules/
│   │   ├── ingestion/         # PDF analysis, extraction, OCR and chunking
│   │   ├── indexing/          # Embedding, validation and vector indexing
│   │   ├── retrieval/         # Hybrid search, fusion, reranking and context
│   │   ├── generation/        # Prompt construction and response generation
│   │   ├── conversations/     # Recent conversation history
│   │   ├── sessions/          # Guest session management
│   │   └── usage/             # Request admission and rate limiting
│   └── workers/               # Session cleanup
├── frontend/                  # HTML, CSS, JavaScript and assets
├── deployment/
│   └── docker-compose.yml     # Qdrant and Redis
├── scripts/
│   └── setup_qdrant.py        # Create collections and payload indexes
├── experiments/               # Stage-specific experiments and benchmarks
├── tests/
│   └── unit/                  # Unit tests
├── system-design/             # Architecture documentation
├── .env.example
├── .gitignore
├── requirements.txt
├── pytest.ini
└── README.md
```

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Web interface |
| GET | `/api/health` | Basic application health response |
| POST | `/api/session/start` | Create a guest session |
| POST | `/api/chat` | Submit documents and/or questions |

The health endpoint does not independently verify all dependencies. Test Ollama, Qdrant and Redis separately if needed.

## Testing and troubleshooting

Run the unit tests from the repository root:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/backend"
python -m pytest tests/unit -v
```

Some experiment scripts require local PDFs or generated JSON files excluded from Git. Supply synthetic test documents and regenerate intermediate outputs before running those experiments.

| Problem | What to check |
| --- | --- |
| Ollama connection refused | Start Ollama and check port 11434. |
| Model not found | Run `ollama list` and pull the two configured models. |
| Tokenizer missing in local cache | Execute the tokenizer pre-download command above in the same user environment. |
| Docker daemon unavailable | Start Docker Desktop or Docker Engine and wait until ready. |
| Qdrant collection missing | Start Docker services and run `python scripts/setup_qdrant.py`. |
| Redis connection refused | Check the Redis container and its port. |
| Python module not found | Activate the virtual environment, install dependencies and set `PYTHONPATH`. |
| MPS device unavailable | Set the cross-encoder runtime device to CPU on unsupported hardware. |
| Tesseract not found | Install the Tesseract executable (not only pytesseract). |
| Advanced OCR fails | Verify platform-compatible PaddlePaddle/PaddleOCR installations and their downloaded models. |

## Current scope and roadmap

ARAGS is a locally developed advanced RAG prototype. It is not yet a production-certified service. Planned improvements include broader document-format coverage, repeatable retrieval and faithfulness evaluation, better citation validation, improved multi-hop reasoning, real-time streaming, larger document collections, and secure cloud deployment.

Do not expose the development service or its database ports directly to the public Internet. A production deployment should include HTTPS, secure cookies, authentication and authorization review, upload restrictions, monitoring, secret management and validation of session isolation and cleanup.

---

ARAGS explores how document understanding, retrieval, model inference and application engineering can work together to deliver useful, evidence-grounded AI responses.
