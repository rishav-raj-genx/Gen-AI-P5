# 📖 Production RAG Chatbot: Alderbridge Employee Rulebook

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-1.5+-green.svg)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Local%20Vector%20Store-orange.svg)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)](https://streamlit.io/)

An offline **Retrieval-Augmented Generation (RAG)** assistant for workplace policy documentation (`Alderbridge-Employee-Rulebook.pdf`). It retrieves locally embedded policy chunks and answers with verbatim, cited excerpts; no API key or remote LLM is used.

---

## 🚀 Key Features

* **Custom PDF Text Cleaner:** Strips repetitive running headers (`ALDERBRIDGE OFFICE SYSTEMS / EMPLOYEE RULEBOOK`), running footers, page count artifacts, and repairs hyphenated line wraps.
* **Semantic Chunking:** Leverages LangChain's `SemanticChunker` (`percentile: 90`) with `sentence-transformers/all-MiniLM-L6-v2` to split text strictly at natural semantic boundary shifts rather than arbitrary token cuts.
* **Local Persistent Vector Database:** Stores normalized embeddings in a local **Chroma** database using Cosine Distance (`hnsw:space: cosine`).
* **Maximal Marginal Relevance (MMR) Retrieval:** Balances semantic relevance and chunk diversity (`lambda_mult=0.7`, `k=3`, `fetch_k=10`) to eliminate redundancy.
* **Extractive answers:** Returns short verbatim excerpts from retrieved policy chunks with page and chunk citations; abstains when no retrieved passage shares enough query terms.
* **Offline by default:** Local Chroma database and cached sentence-transformer embeddings; Hugging Face loading is configured for offline-only mode, and Streamlit telemetry is disabled.
* **Multiple Interfaces:**
  * 🌐 **Streamlit Web App:** Full-featured conversational UI with collapsible source citations.
  * 💻 **Interactive CLI:** Terminal-based REPL for instant query testing.
  * 📓 **Jupyter Notebook (`rag_pdf.ipynb`):** Step-by-step walkthrough of each stage with live outputs.

---

## 📐 Architecture

```mermaid
flowchart TD
    PDF["Alderbridge-Employee-Rulebook.pdf"] --> Loader["PyPDFLoader (8 Pages)"]
    Loader --> Cleaner["Regex Cleaning Pipeline (Strip Headers/Footers & Format Headings)"]
    Cleaner --> EmbedModel["HuggingFace Embeddings (all-MiniLM-L6-v2)"]
    EmbedModel --> Chunker["SemanticChunker (90th Percentile Drift)"]
    Chunker --> ChromaDB["Local Chroma DB (./chroma_db - Cosine Space)"]
    
    Query["User Question"] --> MMR["MMR Retriever (k=3, fetch_k=10)"]
    ChromaDB --> MMR
    MMR --> Extract["Local extractive answer"]
    Extract --> Answer["Verbatim excerpts + page and chunk citations"]
```

---

## 📂 Project Structure

```text
├── Alderbridge-Employee-Rulebook.pdf  # Sample document
├── rag_pdf.ipynb                      # Offline pipeline walkthrough
├── app.py                             # Streamlit Web Chatbot UI + Evaluation Suite
├── chat.py                            # Interactive CLI Chat interface + Evaluation
├── evaluator.py                       # Offline retrieval and answer metrics
├── offline_rag.py                     # Local embeddings, retrieval, and extractive answers
├── rag_pdf.py                         # Standalone execution pipeline
├── requirements.txt                   # Project dependencies
├── .streamlit/config.toml             # Disable Streamlit usage telemetry
└── README.md                          # Documentation
```

---

## 🛠️ Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/Divyanshgupta2580/Gen-AI-3rd-Rag-Chatbot.git
cd Gen-AI-3rd-Rag-Chatbot
```

### 2. Set Up Virtual Environment
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Prepare the embedding model
Download the embedding model once while internet access is available. The application itself loads it from the local cache only:
```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```
Install dependencies and cache the model before disconnecting. For a fully air-gapped machine, transfer the installed Python environment and Hugging Face model cache to it.

### 4. Build the local index
```bash
python rag_pdf.py
```
This reads the PDF, creates semantic chunks, and writes the local Chroma database.

---

## 💬 Usage Options

### Option A: Streamlit Web Chatbot
Launch the web UI locally:
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

### Option B: Interactive Terminal Chat
```bash
python chat.py
```
Or ask a single question directly:
```bash
python chat.py "What are the rules regarding gifts and conflicts of interest?"
```

### Option C: Jupyter Notebook
Launch Jupyter to explore step-by-step:
```bash
jupyter notebook rag_pdf.ipynb
```

---

## 🧪 Grounding, Evaluation & Verification Benchmarks

The built-in evaluator runs locally in `app.py`, `chat.py`, and `evaluator.py`:
- **Hit Rate @ K and MRR:** Compared with known benchmark chunk IDs. Custom questions without labels show `N/A`.
- **Groundedness:** Verifies that every displayed quoted passage exists verbatim in retrieved context; a conservative refusal is marked grounded.
- **Correctness:** For known benchmark questions, checks reference-term coverage and required numeric facts. This is a deterministic heuristic, not an LLM judgment; unlabelled questions show `N/A`.
- **Refusal:** Detects the application's explicit abstention response.
- **Cost and latency:** Local inference cost is `$0.000000` per turn (excluding electricity/hardware); elapsed time is reported separately.

Run the benchmark evaluation suite from the CLI:
```bash
python evaluator.py
# or via the CLI chatbot:
python chat.py --eval
```
Or switch to **📊 Evaluation Suite** in the Streamlit sidebar (`streamlit run app.py`). No API key is required.

| Query | Retrieved Source | Grounded Result |
| :--- | :--- | :--- |
| **"What is the gift approval limit?"** | Policy 04.03, Page 6 | Max **US$50** without prior written approval. |
| **"How many paid sick days do I get?"** | Policy 03.02, Page 5 | **8 paid sick days** per calendar year. |
| **"What is the resignation notice period?"** | Policy 06.03, Page 8 | At least **14 calendar days'** notice requested. |
| **"Can I bring a pet dog to work?"** | No matching excerpt | **Abstains:** No sufficiently relevant passage was retrieved. |

---

## 📜 License
MIT License. Created for Gen AI RAG coursework.
