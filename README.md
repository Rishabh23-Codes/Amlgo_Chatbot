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
- Generates grounded, streaming answers using Groq's llama-3.1-8b-instant
- Displays source passages alongside the answer in a clean Streamlit UI

---

## 🧩 Architecture & Flow

```
                  User Query
                      │
                      ▼
┌─────────────────────────────────────────────────┐
│              Streamlit UI (main.py)             │
│  Chat input → display response + source chunks  │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│             RAG Pipeline (rag_pipeline.py)      │
│                                                 │
│  1. Retriever  ──► FAISS similarity search (k=5)│
│  2. Reranker   ──► CrossEncoder reranking       │
│  3. Prompt     ──► Context + Question injection │
│  4. Generator  ──► Groq LLaMA stream()          │
└──────────────────────┬──────────────────────────┘
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
┌──────────────────┐    ┌───────────────────────┐
│  FAISS VectorDB  │    │  Groq LLM (LLaMA)     │
│  (vectordb/)     │    │  Streaming tokens     │
│ MiniLM embeddings│    │  via langchain-groq   │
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
├── Demo/                              # Demo video,screenshots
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
├── requirements.txt                    # requirement file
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
git clone https://github.com/Rishabh23-Codes/Amlgo_Chatbot.git
cd Amlgo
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

#### 🎥 Demo – Streaming RAG Chatbot

> Watch the chatbot in action — real-time streaming responses, retrieval from documents, and grounded answers using a RAG pipeline.

<video src="https://github.com/user-attachments/assets/6f4185c4-58c0-49f9-b93e-62b1fa198512" controls width="900"></video>


> **Can't play inline?** [📥 Download Chatbot Demo Video](./Demo/video.mp4)

---

### Run Chunk Size Evaluation

```bash
uv run python evaluation.py
```

This evaluates chunk sizes from 100 to 300 tokens and reports average keyword-match scores per size, helping identify the optimal chunk size (found to be **300**, score **0.594**).

---

## 🤖 Model & Embedding Choices

### Embedding Model: `all-MiniLM-L6-v2`

- Produces **384-dimensional dense vectors** optimized for semantic similarity
- Lightweight enough to run locally on CPU with no GPU required
- Strong performance on sentence-level retrieval tasks, well-suited for policy/legal text
- Available via `sentence-transformers` / `langchain-huggingface`

### LLM: `llama-3.1-8b-instant` via Groq

- 8B parameter instruction-tuned model with strong reading comprehension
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

**Query 1:** *"What are fees and taxes?"*
> **Answer:** We charge sellers for the use of our Services. In some cases, buyers may also be charged for supplemental services such as authentication or storage services for items in certain categories. If you are a seller, you are liable for fees arising out of all sales made using some or all of our Services, even if sales terms are finalized or payment is made outside of eBay. If your payment method fails or your account is past due, we may place restrictions on your account.

**Query 2:** *"When can an account be suspended?"*
> **Answer:** An account can be suspended, limited, or terminated if you use our Services and are not able to form legally binding contracts (for example, if you are under 18 years old), are a person with whom transactions are prohibited under economic or trade sanctions, or if you breach our systems, Services, or policies. We may also place restrictions or suspensions if your payment method fails or your account is past due.

### ⚠️ Partial / Edge Cases

**Query 3:** *"What are seller responsibilities?"*
> **Answer:** *(Partial answer)* According to the retrieved context, sellers assume full responsibility for the item offered and the accuracy and content of the listing, including listing content created using tools offered by eBay or third parties. They must also comply with all laws and regulations applicable to the international sale, purchase, and shipment of items. Complete parameters for general seller performance criteria are missing from this context slice.

**Query 4:** *"What happens if policies are violated?"*
> **Answer:** *(Partial answer)* When an issue arises, eBay may consider the user's performance history and specific circumstances in applying policies, and may choose to be more lenient with enforcement. If a policy on buying or selling outside of eBay is violated, you may be charged final value fees. However, the exact technical or legal steps resulting from general policy circumvention are not fully detailed in this slice.

---

## 📊 Chunk Size Evaluation Results

Evaluation run on fixed keyword-match test cases across the tested chunk configuration spectrum:

| Chunk Size | Avg Keyword Match Score |
|:---|:---|
| 100 | 0.481 |
| 150 | 0.525 |
| 200 | 0.481 |
| 250 | 0.544 |
| **300** | **0.594** 🏆 |

**BEST CHUNK SIZE:** `300`  
**BEST SCORE:** `0.594`

> **Optimization Note:** Larger chunks (300 characters) successfully resolved the heavy context fragmentation observed in smaller slices (100–150 characters), preventing sentences from cutting off mid-thought and drastically improving keyword retention rates during generation loops.

---

## 🔹 Result (Chunk Evaluation)
![Chunk Evaluation](./Demo/image.png)

---


## ⚠️ Limitations & Known Issues

- **Context Window Fragmentation** — Text chunks smaller than 200 characters split cross-references and cut clauses mid-sentence (e.g., separating policy violations from their corresponding penalty actions), yielding an artificially low baseline retrieval rate.

- **FAISS Score Metrics** — Because FAISS operates on L2 distance vectors by default, lower distance scores indicate higher text affinity. High-distance retrievals (e.g., scores > 1.2) should be systematically discarded using strict filters to avoid polluting the prompt with irrelevant content.
- **Single PDF Scope Constraint** — Current embedding indexing assumes a single-document structure focused exclusively on the target PDF agreement. Multi-file retrieval demands metadata-scoped metadata indexing.