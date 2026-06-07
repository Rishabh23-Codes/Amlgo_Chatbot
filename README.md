# 🤖 RAG Chatbot – Fine-Tuned Retrieval-Augmented Generation with Streaming Responses

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-orange)
![Groq](https://img.shields.io/badge/LLM-Groq%20LLaMA3.3-purple)
![HuggingFace](https://img.shields.io/badge/Embeddings-MiniLM-yellow)

An end-to-end AI-powered chatbot that answers user queries grounded in a provided document set (Terms & Conditions, Privacy Policies, Legal Contracts). Built with a full RAG pipeline — document ingestion → chunking → semantic embeddings → FAISS vector search → cross-encoder reranking → LLaMA 3.3 streaming generation — served via a Streamlit interface.

---

## 📑 Table of Contents

- [💡 About](#-about)
- [🧩 Architecture & Flow](#-architecture--flow)
- [📂 Project Structure](#-project-structure)
- [🛠️ Tech Stack](#-tech-stack)
- [⚙️ Prerequisites](#-prerequisites)
- [🚀 Installation & Setup](#-installation--setup)
- [▶️ Running the Chatbot](#-running-the-chatbot)
- [🔧 Preprocessing & Building the Vector DB](#-preprocessing--building-the-vector-db)
- [🤖 Model & Embedding Choices](#-model--embedding-choices)
- [💬 Sample Queries & Outputs](#-sample-queries--outputs)
- [📊 Chunk Size Evaluation Results](#-chunk-size-evaluation-results)
- [⚠️ Limitations & Known Issues](#-limitations--known-issues)

---

## 💡 About

This project implements a production-quality RAG chatbot capable of answering questions about a provided document (~10,500+ words). The system:

- Chunks and embeds the document into a FAISS vector database
- Retrieves the top-k most relevant chunks using semantic similarity search
- Reranks retrieved chunks using a cross-encoder for better precision
- Generates grounded, streaming answers using Groq's LLaMA 3.3 70B
- Displays source passages alongside the answer in a clean Streamlit UI

---

## 🧩 Architecture & Flow

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────┐
│              Streamlit UI (main.py)             │
│  Chat input → display response + source chunks │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│             RAG Pipeline (rag_pipeline.py)      │
│                                                 │
│  1. Retriever  ──► FAISS similarity search (k=5)│
│  2. Reranker   ──► CrossEncoder reranking       │
│  3. Prompt     ──► Context + Question injection │
│  4. Generator  ──► Groq LLaMA3.3 stream()       │
└──────────────────────┬──────────────────────────┘
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
┌──────────────────┐    ┌───────────────────────┐
│  FAISS VectorDB  │    │  Groq LLM (LLaMA 3.3) │
│  (vectordb/)     │    │  Streaming tokens      │
│  MiniLM embeddings│   │  via langchain-groq    │
└──────────────────┘    └───────────────────────┘
```

**End-to-End Data Flow:**

```
PDF Document
    │
    ▼  document_loader.py (PyPDFLoader)
Raw Pages
    │
    ▼  chunker.py (RecursiveCharacterTextSplitter, size=550, overlap=110)
Text Chunks
    │
    ▼  embedder.py (all-MiniLM-L6-v2 → 384-dim vectors)
Embeddings
    │
    ▼  vector_store.py (FAISS index saved to vectordb/faiss_200/)
FAISS Index
    │
    ▼  retriever.py (similarity search, k=5)
Top-5 Chunks
    │
    ▼  reranker.py (ms-marco-MiniLM-L-6-v2 CrossEncoder)
Reranked Chunks
    │
    ▼  prompt_template.py (context + question injection)
Formatted Prompt
    │
    ▼  generator.py (Groq ChatGroq, stream=True)
Streaming Response → Streamlit UI
```

---

## 📂 Project Structure

```
AMLGO/
│
├── data/
│   └── AI Training Document.pdf       # Source document (~10,500+ words)
│
├── chunks/                             # (Optional) saved chunk text files
│
├── vectordb/
│   └── faiss_200/
│       ├── index.faiss                 # FAISS binary index
│       └── index.pkl                   # Docstore / metadata pickle
│
├── src/
│   ├── chunker.py                      # RecursiveCharacterTextSplitter logic
│   ├── config.py                       # Model name config (MODEL constant)
│   ├── document_loader.py              # PyPDFLoader / TextLoader wrapper
│   ├── embedder.py                     # HuggingFace MiniLM embedding loader
│   ├── generator.py                    # Groq ChatGroq LLM + prompt setup
│   ├── prompt_template.py              # RAG system prompt template
│   ├── rag_pipeline.py                 # Orchestrates retrieve → rerank → generate
│   ├── reranker.py                     # CrossEncoder ms-marco reranker
│   ├── retriever.py                    # FAISS similarity retriever (k=5)
│   └── vector_store.py                 # FAISS create / save / load helpers
│
├── main.py                             # Streamlit app with streaming UI
├── evaluation.py                       # Chunk size evaluation script
├── .env                                # GROQ_API_KEY (git-ignored)
├── .env.example                        # Environment variable template
├── pyproject.toml                      # uv project dependencies
├── uv.lock                             # Locked dependency versions
├── .python-version                     # Pinned Python version
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **UI** | Streamlit | Chat interface with streaming, source display, sidebar |
| **LLM** | Groq – `llama-3.3-70b-versatile` | Fast inference with streaming support |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim semantic embeddings |
| **Vector DB** | FAISS (CPU) | Approximate nearest-neighbour search |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Precision reranking of top-k chunks |
| **RAG Framework** | LangChain | Document loaders, text splitters, retriever abstraction |
| **PDF Parsing** | PyPDFLoader (LangChain Community) | Page-level document loading |
| **Package Manager** | uv | Fast Python dependency management |

---

## ⚙️ Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) package manager
- A free [Groq API key](https://console.groq.com)

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd AMLGO
```

### 2. Install Dependencies

```bash
# Install uv if not already installed
pip install uv

# Install all project dependencies
uv sync
```

### 3. Set Environment Variables

```bash
cp .env.example .env
# Edit .env and add your Groq API key:
# GROQ_API_KEY=your_groq_api_key_here
```

---

## ▶️ Running the Chatbot

```bash
uv run streamlit run main.py
```

Open your browser at `http://localhost:8501`.

The app will **auto-build the vector database** on first launch if `vectordb/faiss_200/index.faiss` does not exist — no manual preprocessing step is needed.

> **Sidebar** shows: current model name and total indexed chunks count.  
> **Clear Chat** button resets conversation history.

---

## 🔧 Preprocessing & Building the Vector DB

The vector DB is built automatically by `main.py` on first run. To rebuild it manually or run evaluation:

### Manual Build

```python
# From project root
from src.document_loader import load_document
from src.chunker import create_chunks
from src.embedder import get_embedding_model
from src.vector_store import create_vector_store, save_vector_store

docs = load_document("data/AI Training Document.pdf")
chunks = create_chunks(docs, chunk_size=550, chunk_overlap=110)
embeddings = get_embedding_model()
vectordb = create_vector_store(chunks, embeddings)
save_vector_store(vectordb, "vectordb/faiss_200")
```

### Run Chunk Size Evaluation

```bash
uv run python evaluation.py
```

This evaluates chunk sizes from 100 to 800 tokens and reports average keyword-match scores per size, helping identify the optimal chunk size (found to be **550**, score **0.750**).

---

## 🤖 Model & Embedding Choices

### Embedding Model: `all-MiniLM-L6-v2`

- Produces **384-dimensional dense vectors** optimized for semantic similarity
- Lightweight enough to run locally on CPU with no GPU required
- Strong performance on sentence-level retrieval tasks, well-suited for policy/legal text
- Available via `sentence-transformers` / `langchain-huggingface`

### LLM: `llama-3.3-70b-versatile` via Groq

- 70B parameter instruction-tuned model with strong reading comprehension
- Groq's inference infrastructure provides **sub-second token streaming** (ideal for real-time UX)
- Accessed via `langchain-groq` with `.stream()` for token-by-token output

### Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

- Cross-encoder architecture scores each (query, chunk) pair jointly for **higher precision** than bi-encoder retrieval alone
- Applied on top of FAISS top-5 results before sending context to the LLM
- Significantly reduces irrelevant context in the prompt

### Vector Database: FAISS (CPU)

- In-memory approximate nearest-neighbour index persisted to disk
- Fast similarity search with no external server required
- Saved as `index.faiss` + `index.pkl` for instant reload

---

## 💬 Sample Queries & Outputs

### ✅ Success Cases

**Query 1:** *"What are the fees and taxes sellers are charged?"*
> The document specifies that sellers are subject to transaction fees, payment processing charges, and applicable taxes based on their jurisdiction. Tax collection obligations may fall on the seller depending on regional regulations...

**Query 2:** *"What happens if a seller violates platform policies?"*
> According to the document, policy violations can result in account suspension or permanent termination. The platform reserves the right to withhold pending payments during an investigation of suspected violations...

**Query 3:** *"What are the seller's delivery obligations?"*
> Sellers are required to fulfill orders within the stated processing time, provide valid tracking information, and ensure items match their listed descriptions. Failure to meet delivery standards may result in penalties or account restrictions...

### ⚠️ Partial / Edge Cases

**Query 4:** *"What is the refund policy for digital goods?"*
> The document mentions refund eligibility conditions but does not provide a distinct policy specifically for digital goods. General refund guidelines apply — buyers may request a return within the stated window if the item does not match its description...

**Query 5:** *"What are the arbitration procedures?"*
> *(Partial answer)* The document references dispute resolution and arbitration clauses but does not elaborate on procedural steps in the retrieved sections. The answer may be incomplete as this detail may appear in sections not returned by the retriever.

---

## 📊 Chunk Size Evaluation Results

Evaluation run on 3 keyword-match test cases across 15 chunk sizes (100–800):

| Chunk Size | Avg Score |
|-----------|-----------|
| 100 | 0.167 |
| 150 | 0.417 |
| 200 | 0.333 |
| 250 | 0.167 |
| 300 | 0.500 |
| 350 | 0.667 |
| 400 | 0.667 |
| 450 | 0.500 |
| 500 | 0.667 |
| **550** | **0.750** ✅ |
| 600 | 0.667 |
| 650 | 0.417 |
| 700 | 0.583 |
| 750 | 0.583 |
| 800 | 0.250 |

**Best chunk size: 550 | Best score: 0.750**

> Chunk overlap is set to 20% of chunk size (e.g., 110 for size 550) to preserve context across boundaries.

---

## ⚠️ Limitations & Known Issues

- **Hallucination risk** — If retrieved chunks are tangentially related, the LLM may extrapolate beyond the document. The strict RAG prompt mitigates this but does not eliminate it entirely.
- **Retrieval ceiling** — The keyword-match evaluator caps scoring at keyword presence; nuanced answers with synonyms may score lower than deserved.
- **Single-document scope** — The system is built around one document. Multi-document support would require namespace-aware retrieval.
- **Reranker latency** — The CrossEncoder adds ~200–400ms per query on CPU. For production, a GPU or lighter reranker model is recommended.
- **Context window limits** — Very broad questions may exceed the useful context window if many long chunks are injected simultaneously.
