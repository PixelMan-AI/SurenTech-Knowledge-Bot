# Agent Context & System Architecture

If you are an AI developer (e.g., Claude Code, Cursor) resuming this project, here is the technical layout and architectural context[cite: 1].

## 🛠️ Tech Stack & Dependencies
- **Core Language:** Python 3.10+[cite: 1]
- **Frontend UI:** Streamlit (utilizing `st.session_state` for chat memory and UI state management)[cite: 1, 6].
- **AI Ecosystem:** 
  - `google-generativeai` (Gemini SDK used for both LLM reasoning and embedding generation)[cite: 1, 6].
- **Mathematical Testing & Operations:** `numpy` (vector manipulations, evaluation arrays, and native cosine similarity computations)[cite: 1, 6].
- **Environment Management:** `python-dotenv` (secure credentials loading)[cite: 1, 6].
- **Data Serialization:** `pickle` (for robust local disk caching of the vector store)[cite: 1, 6].

## 🧠 Architecture Decisions
- **Chunking Strategy:** Fixed-size chunking (Size: 500 characters, Overlap: 100 characters) via custom Python implementation[cite: 1, 6].
- **Vectorization:** Driven by `models/gemini-embedding-001` via Google AI SDK[cite: 6]. To mitigate 429/504 API rate limits, a custom batching (Batch Size: 25) and backoff retry mechanism (15-second sleep) are implemented directly in the core code pipeline[cite: 3, 6].
- **Hybrid Caching Strategy:** To eliminate redundant vector generation and save API quota, embeddings are stored on the hard drive via a local disk cache file (`vector_store_cache.pkl`)[cite: 1, 6]. On application startup, the system first attempts to load from this disk cache[cite: 1, 6].
- **Retrieval Pipeline:** Matches user query embedding against the cached vector store using `numpy` dot products (Cosine Similarity)[cite: 1, 6]. Extracts **Top-K (k=3)** relevant chunks[cite: 1, 6].
- **LLM Reasoning & Validation:** `gemini-2.5-flash` with concrete system instructions to enforce alignment, take advantage of superior Persian comprehension, and strictly block out-of-scope answers (Threshold $< 0.3$)[cite: 1, 6].

## 🧪 Automated Evaluation Suite (`run_evals.py`)
To ensure compliance, accuracy, and anti-hallucination behavior before deployment, the system includes an automated evaluation framework[cite: 1, 8].

It calculates the cosine similarity for every test question:
$$Similarity = \frac{A \cdot B}{\|A\| \|B\|}$$

If the score falls below $0.3$, the system forcefully rejects the prompt without processing it through the LLM, protecting token usage and ensuring strict organizational scope[cite: 1, 6, 8].

## 📁 Directory Structure
```text
├── .env                  # Local sensitive API keys (Git-ignored)
├── .gitignore            # Specifying files to exclude from source control
├── app.py                # Main Streamlit application containing the RAG pipeline
├── run_evals.py          # Automated evaluation and test suite execution script
├── requirements.txt      # Production and test dependencies
├── vector_store_cache.pkl # Local serialized database for stable disk caching
├── docs/                 # SurenTech knowledge base markdown assets
└── agentic-brain/        # Project blueprint and operational metrics[cite: 1]