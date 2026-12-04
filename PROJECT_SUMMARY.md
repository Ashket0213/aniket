# LawBot 2.0 — Project Summary & Status Report

**Last Updated:** December 2026  
**Repository:** `LawBot-2.0`  
**Stack:** FastAPI, SentenceTransformers (`LegalBERT`), Scikit-learn (TF-IDF fallback), PyMuPDF, OpenAI SDK (Gemini / OpenAI), SQLite, Vanilla HTML/CSS/JS

---

## 1. What the Project Aims to Do

**LawBot 2.0** is an AI-powered Indian legal assistance web platform designed to make legal information accessible, grounded, and actionable for everyday users while connecting them with legal professionals when needed.

Its core objectives are:
1. **Grounded Legal Q&A (RAG Pipeline):** Allow users to describe a real-world situation or legal question in plain English, retrieve the most relevant **Indian Penal Code (IPC)** provisions using semantic search, and generate clear, plain-language explanations grounded strictly in the retrieved statutory text (avoiding hallucinated laws).
2. **Legal Document Analysis:** Allow users to upload legal PDFs (contracts, agreements, notices, affidavits) to automatically extract text, generate a structured multi-paragraph summary, identify and rank key clauses by importance (`High` / `Medium` / `Low`), and extract metadata (document type, parties, key dates, jurisdiction).
3. **Lawyer Connect & Consultation Booking:** Provide a searchable directory of legal advocates filterable by specialization, location, and language, along with profile views and a consultation request submission workflow persisted in a database.
4. **Model Transparency & Evaluation:** Expose model architecture details, training loss progression, retrieval accuracy benchmarks, and document-analysis evaluation status via a dedicated dashboard.

> **Disclaimer built into the platform:** LawBot 2.0 provides AI-generated legal information for educational and informational purposes only and is not a substitute for professional legal advice.

---

## 2. Architecture & Repository Layout

```text
LawBot-2.0/
├── backend/
│   ├── main.py                # Unified FastAPI server, RAG Q&A, retrieval index, API routes, static mount
│   ├── legal_sections.py      # Statutory IPC metadata & legal text lookup (47 keys / 46 unique sections)
│   ├── document_analysis.py   # PyMuPDF text extraction + Gemini structured clause/summary analysis
│   ├── lawyer_connect.py      # Lawyer filtering, profile lookup, consultation CRUD logic
│   ├── database.py            # SQLite setup (WAL mode), schema creation, 12 seeded lawyer records
│   ├── evaluation.py          # Parses evaluation_report.txt & data/evaluation_results.json for UI/API
│   └── lawbot.db              # SQLite database file (lawyers + consultation_requests)
├── frontend/
│   ├── index.html             # Main 2x2 feature dashboard
│   ├── legal-qa.html          # Conversational "Ask LawBot" chat UI (calls POST /legal/query)
│   ├── document-analysis.html # PDF drag-and-drop upload & clause/summary viewer
│   ├── lawyer-connect.html    # Filterable advocate directory, profile modal, consultation modal
│   ├── evaluation.html        # Model card, training loss bars/table, retrieval & doc metrics
│   ├── lawlens.css / .js      # Shared v2 design system and unified client-side controllers
│   └── README.txt             # Instructions to serve UI via FastAPI (not Live Server)
├── data/
│   ├── train_1.xlsx .. 5.xlsx # Raw training spreadsheets
│   ├── sections_clean.csv     # 23,981 cleaned fact-pattern -> IPC section pairs (46 unique sections)
│   ├── section_embs.npy       # Cached dense embeddings (currently 23,981 x 384 float32)
│   └── section_embs_ids.txt   # Cached section ID index matching section_embs.npy
├── config.json / tokenizer*   # LegalBERT SentenceTransformer config & tokenizer files
├── 1_Pooling/config.json      # Mean-pooling config (768-dim)
├── run_evaluation.py          # Standalone retrieval evaluation & plot/report generator
├── evaluation_report.txt      # Text benchmark output
├── performance_chart.png      # Bar chart of retrieval metrics
├── confusion_matrix.png       # Top-20 class top-1 confusion matrix heatmap
├── requirements.txt           # Runtime Python dependencies
├── requirements-dev.txt       # Evaluation/plotting/test extras (matplotlib, seaborn, pytest, httpx)
└── .env.example               # Environment variable template
```

---

## 3. Work Completed So Far

### A. Fine-Tuned Legal Retrieval Model & Dataset
- **Base Model:** `nlpaueb/legal-bert-base-uncased` fine-tuned as a `SentenceTransformer` (`BertModel` + Mean Pooling, 768-dim, max sequence length 512, cosine similarity).
- **Training Configuration:** Trained for **6 epochs** (`batch_size=8`, `lr=5e-5`, fused `AdamW`, `MultipleNegativesRankingLoss` with scale `20.0`) on **23,481** query–provision pairs. Training loss converged from `0.3705` (step 500) to `0.1161` (step 17,500).
- **Corpus & Statutory Coverage:**
  - `data/sections_clean.csv` contains **23,981** cleaned fact-pattern rows (after stripping 13 header/blank rows from 23,994 raw rows) spanning **46 unique IPC sections**.
  - `backend/legal_sections.py` provides full statutory act name, section number, title, and official provision text for all 46 sections present in the dataset (`Sections missing = []`).
- **Resilient Retrieval Fallback Chain (`backend/main.py`):**
  1. Local fine-tuned weights (`model.safetensors` or `pytorch_model.bin` in repo root) if present.
  2. `EMBEDDING_MODEL` env var or public `sentence-transformers/all-MiniLM-L6-v2`.
  3. In-memory `TfidfVectorizer` (1–2 n-grams) if neural dependencies/models are unavailable.
  - Embeddings are cached to `data/section_embs.npy` and validated on startup for row count, ID alignment, and embedding dimension.

### B. Backend API (`backend/main.py` & Modules)
All core endpoints are implemented in a unified FastAPI server that also mounts `frontend/` at `/`:
- `POST /legal/query` — Retrieves Top-K (`default 5`) deduplicated IPC sections above the relevance threshold (`0.65` neural / `0.10` TF-IDF), builds grounded context, and generates an explanation via Gemini (`gemini-3.5-flash-lite`) or OpenAI (`gpt-4o-mini`). Returns `answer`, `references`, `retrieval` metadata, and `disclaimer`.
- `POST /predict` — Legacy endpoint returning top-3 sections and a single-section explanation (`generate_section_explanation`) for backward compatibility.
- `POST /documents/analyze` — Accepts `.pdf` uploads, extracts per-page text with PyMuPDF (`fitz`), truncates at 30,000 characters if needed, and prompts Gemini to return structured `summary`, `clauses` (with `High`/`Medium`/`Low` importance), and `metadata` (`document_type`, `parties`, `key_dates`, `jurisdiction`).
- `GET /lawyers`, `GET /lawyers/filters`, `GET /lawyers/{lawyer_id}` — Dynamic SQLite filtering by specialization, location, and language.
- `POST /consultations`, `GET /consultations` — Persists consultation requests in `backend/lawbot.db` and lists stored requests.
- `GET /evaluation/data` — Serves model metadata, 35 training loss checkpoints, runtime config, parsed retrieval metrics, and document analysis evaluation status.
- `GET /health` — Readiness probe reporting active retrieval backend, loaded model, weight presence, corpus stats, and LLM configuration status.

### C. Frontend UI (`frontend/`)
- **Dashboard (`index.html`):** Clean navigation and 2x2 feature cards linking to all 4 modules, plus legal disclaimer footer.
- **Ask LawBot (`legal-qa.html`):** Full-viewport conversational chat interface with starter prompt chips, typing indicator, formatted responses, and statutory reference cards showing section title, legal provision text, confidence badge, and similarity score.
- **Document Analysis (`document-analysis.html`):** Drag-and-drop / file-picker PDF upload, loading state, document metadata card, summary view, and importance-badged clause cards (controller consolidated in `frontend/lawlens.js`).
- **Lawyer Connect (`lawyer-connect.html`):** Filter bar, lawyer card grid with initials avatars, profile detail modal, and consultation request modal with an embedded offline `MOCK_LAWYERS` fallback (controller consolidated in `frontend/lawlens.js`).
- **Evaluation Dashboard (`evaluation.html`):** Dynamically fetches `/evaluation/data` to display architecture/training/system cards, epoch loss progression bars & checkpoint table, retrieval metrics, and N/A placeholders for document-analysis metrics.
- **Legacy Cleanup:** Removed obsolete v1 prototype assets (`chat.html`, `script.js`, `script.json`, `styles.css`) and eliminated duplicate inline JS controllers from `document-analysis.html` and `lawyer-connect.html`.

### D. Evaluation Tooling & Recorded Benchmarks
- `evaluation_report.txt` records retrieval benchmarks on `23,982` rows:
  - **Accuracy:** `0.7249` | **Weighted Precision:** `0.6857` | **Weighted Recall:** `0.7249` | **Weighted F1:** `0.6707`
  - **Top-1:** `0.7248` | **Top-3:** `0.8772` | **Top-5:** `0.8980` | **Avg Inference Time:** `13.90 ms/query`
- `run_evaluation.py` was recently refactored to filter held-out test queries against `train_*.xlsx`, support the same model fallback chain (`LegalBERT -> EMBEDDING_MODEL / MiniLM -> TF-IDF`), and output `data/evaluation_results.json` alongside `evaluation_report.txt`, `performance_chart.png`, and `confusion_matrix.png`.

---

## 4. Current Local Workspace State

Checking the workspace right now shows the following active state:
- **Fine-tuned weights are NOT present locally:** Neither `model.safetensors` nor `pytorch_model.bin` exists in the repository root (both are gitignored). Consequently, `data/section_embs.npy` currently holds `(23981, 384)` embeddings generated by the 384-dim `all-MiniLM-L6-v2` fallback model rather than the 768-dim fine-tuned LegalBERT model.
- **`.env` is not configured locally:** Only `.env.example` exists, so `GEMINI_API_KEY` / `OPENAI_API_KEY` are unset. Retrieval works, but LLM explanations (`/legal/query`) and PDF analysis (`/documents/analyze`) return unconfigured-service messages until a key is added.
- **Database state:** `backend/lawbot.db` is initialized with `12` seeded lawyers and `0` consultation requests.
- **Uncommitted git changes:** 10 files are modified (`README.md`, `.gitignore`, `requirements.txt`, `backend/main.py`, `backend/evaluation.py`, `backend/document_analysis.py`, `run_evaluation.py`, `frontend/evaluation.html`, `frontend/lawlens.js`, `frontend/README.txt`) and 2 files are untracked (`.env.example`, `requirements-dev.txt`) since the `Initial commit`.
- **`data/evaluation_results.json` has not been generated yet** from the updated `run_evaluation.py`.

---

## 5. What Is Pending (Prioritized)

### P0 — Required for Full End-to-End Functionality
1. **Obtain / Place Fine-Tuned LegalBERT Model Weights:**
   - Add `model.safetensors` (or `pytorch_model.bin`) to the repository root (or configure `EMBEDDING_MODEL` to point to a hosted Hugging Face repo), then delete `data/section_embs.npy` / `data/section_embs_ids.txt` so 768-dim LegalBERT embeddings are recomputed.
2. **Configure Environment Secrets (`.env`):**
   - Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (and/or `OPENAI_API_KEY`) to enable RAG legal explanations and PDF document analysis.
3. **Fix `OPENAI_API_KEY` Support in Document Analysis (`backend/document_analysis.py`):**
   - Unlike `backend/main.py`, `_get_llm_client()` in `backend/document_analysis.py` only checks `GEMINI_API_KEY` and ignores `OPENAI_API_KEY`. Unifying the LLM client helper across both modules is pending.

### P1 — Code Cleanup
4. **Clean Up Duplicate / Placeholder Legal Section Metadata (`backend/legal_sections.py`):**
   - Remove or normalize the `IP_326` typo key alongside `IPC_326` (verify whether any row in `sections_clean.csv` uses `IP_326`).
   - Replace the placeholder text for `IPC_124B` with accurate statutory context/notes (or verify its status in IPC).

### P2 — Evaluation, Testing & Verification
7. **Automated Test Suite (`tests/`):**
   - `pytest` and `httpx` are declared in `requirements-dev.txt`, but **no tests exist yet**.
   - Pending tests: FastAPI endpoint tests (`/health`, `/legal/query`, `/predict`, `/documents/analyze`, `/lawyers*`, `/consultations`, `/evaluation/data`), retrieval/deduplication unit tests, PDF parser edge-case tests, and LLM mock tests.
8. **Document Analysis Evaluation Benchmark:**
   - `ROUGE Score`, `Clause Extraction Precision`, and `Clause Extraction Recall` in `backend/evaluation.py` and `frontend/evaluation.html` are currently `N/A` / `not_evaluated`.
   - Requires curating or sourcing a labelled Indian legal contract/clause dataset (e.g., CUAD-style or custom annotated PDFs) and implementing an evaluation script that writes results into `data/evaluation_results.json`.
9. **Re-run & Validate Held-Out Retrieval Evaluation (`run_evaluation.py`):**
   - The existing `evaluation_report.txt` reports `Total dataset size: 23982` and `Test dataset size (held-out): 23982` (meaning the previous report did not actually exclude training rows). Once fine-tuned weights are restored, run `python run_evaluation.py` to verify true held-out metrics and generate `data/evaluation_results.json`.

### P3 — Feature Expansion & Production Readiness
10. **Expand Legal Corpus Beyond 46 IPC Sections (BNS & Other Acts):**
    - Currently limited to 46 IPC sections. Pending expansion includes:
      - **Bharatiya Nyaya Sanhita (BNS), 2023** mapping/cross-references (since BNS replaced IPC in India), plus BNSS / BSA.
      - Additional high-demand civil/special laws (IT Act, Consumer Protection Act, Contract Act, CrPC/Family/Labour statutes).
11. **Document Analysis Robustness & OCR:**
    - Add OCR support (e.g., Tesseract / `pdf2image` or Gemini multimodal PDF input) for scanned/image-based PDFs, which currently return HTTP 400.
    - Handle documents >30,000 characters via chunked map-reduce summarization instead of hard truncation.
    - Enforce a maximum upload file size limit on `POST /documents/analyze` to prevent memory exhaustion.
12. **Lawyer Connect Production Features:**
    - Replace static 12-lawyer seed data with real onboarding/verification or admin management UI.
    - Add consultation status updates (`Pending` -> `Confirmed` / `Completed`), notifications (email/SMS), and a view/dashboard for advocates or admins (currently `GET /consultations` is an open demo endpoint with no auth).
    - Reconcile the 12 backend DB lawyers (`backend/database.py`) with the 10 different `MOCK_LAWYERS` in `frontend/lawyer-connect.html`.
13. **Conversational Memory, Auth & Persistence:**
    - `legal-qa.html` currently sends isolated single-turn `POST /legal/query` requests without chat history persistence or multi-turn follow-up context.
14. **Security, Rate Limiting & Deployment:**
    - Tighten CORS (`allow_origins=["*"]` in `backend/main.py`), add API rate limiting, add request/upload size limits, commit the current local refactor cleanly to git, and add containerization (`Dockerfile`) / deployment configuration.

---

## 6. Quick Start (Current Build)

```bash
# 1. Activate environment & install dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure API key (required for AI explanations and PDF analysis)
cp .env.example .env
# Edit .env and add GEMINI_API_KEY=...

# 3. Start unified server (API + Frontend at http://127.0.0.1:8000)
python -m backend.main

# 4. (Optional) Run retrieval evaluation
pip install -r requirements-dev.txt
python run_evaluation.py
```
