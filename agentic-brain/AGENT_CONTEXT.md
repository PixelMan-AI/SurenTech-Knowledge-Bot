# Agent Context & System Architecture

If you are an AI developer (e.g., Claude Code, Cursor) resuming this project, here is the technical layout and architectural context[cite: 16].

## 🛠️ Tech Stack & Dependencies
- **Core Language:** Python 3.10+[cite: 16]
- **Frontend UI:** Streamlit (utilizing `st.session_state` for chat memory and UI state management)[cite: 16].
- **AI Ecosystem:** 
  - `google-generativeai` (Gemini SDK used exclusively for LLM reasoning/generation)[cite: 16].
  - `sentence-transformers` (Used for **100% Local Embedding** generation)[cite: 16].
- **Mathematical Testing & Operations:** `numpy` (vector manipulations, evaluation arrays, and native cosine similarity computations)[cite: 16].
- **Environment Management:** `python-dotenv` (secure credentials loading)[cite: 16].
- **Data Serialization:** `pickle` (for robust local disk caching of the vector store)[cite: 16].

## 🧠 Architecture Decisions
- **Chunking Strategy:** Fixed-size chunking (Size: 500 characters, Overlap: 100 characters) via custom Python implementation[cite: 16].
- **Vectorization:** `paraphrase-multilingual-MiniLM-L12-v2` via `sentence-transformers`. It runs completely offline on the local machine, generating **384-dimensional** vectors, mitigating all 429/504 API rate limits[cite: 16].
- **Hybrid Caching Strategy:** To eliminate redundant vector generation, embeddings are stored on the hard drive via a local disk cache file (`vector_store_cache.pkl`)[cite: 16]. On application startup, the system first attempts to load from the disk cache[cite: 16].
- **Retrieval Pipeline:** Matches user query embedding against the cached vector store using `numpy` dot products (Cosine Similarity)[cite: 16]. Extracts **Top-K (k=3)** relevant chunks[cite: 16].
- **LLM Reasoning & Validation:** `gemini-2.5-flash` with concrete system instructions to enforce alignment, take advantage of superior Persian comprehension, and strictly block out-of-scope answers (Threshold $< 0.3$)[cite: 16].

## 🧪 Automated Evaluation Suite (`run_evals.py`)
To ensure compliance, accuracy, and anti-hallucination behavior before deployment, the system includes an automated evaluation framework. 

It calculates the cosine similarity for every test question:
$$Similarity = \frac{A \cdot B}{\|A\| \|B\|}$$

If the score falls below $0.3$, the system forcefully rejects the prompt without processing it through the LLM, protecting token usage and ensuring strict organizational scope.

## 📁 Directory Structure
```text
├── .env                  # Local sensitive API keys (Git-ignored)
├── .gitignore            # Specifying files to exclude from source control
├── app.py                # Main Streamlit application containing the RAG pipeline
├── run_evals.py          # Automated evaluation and test suite execution script
├── requirements.txt      # Production and test dependencies
├── vector_store_cache.pkl # Local serialized database for stable disk caching
├── docs/                 # SurenTech knowledge base markdown assets
└── agentic-brain/        # Project blueprint and operational metrics