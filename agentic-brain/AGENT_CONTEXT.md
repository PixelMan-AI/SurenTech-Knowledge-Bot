# Agent Context & System Architecture

If you are an AI developer (e.g., Claude Code, Cursor) resuming this project, here is the technical layout and architectural context.

## 🛠️ Tech Stack & Dependencies
- **Core Language:** Python 3.10+
- **Frontend UI:** Streamlit (utilizing `st.session_state` for local vector store caching and chat memory).
- **AI Ecosystem:** `google-generativeai` (Gemini SDK).
- **Mathematical Processing:** `numpy` (vector manipulations and native cosine similarity computations).
- **Environment Management:** `python-dotenv` (secure credentials loading).

## 🧠 Architecture Decisions
1. **Chunking Strategy:** Fixed-size chunking (Size: 500 characters, Overlap: 100 characters) via custom Python implementation.
2. **Vectorization:** `models/text-embedding-004` applied as **Batch Embedding** on application startup.
3. **Retrieval Pipeline:** Matches user query embedding against the cached vector store using `numpy` dot products. Extracts **Top-K (k=3)** relevant chunks.
4. **LLM Reasoning:** `gemini-1.5-flash` with concrete system instructions to enforce alignment and strictly block out-of-scope answers (Threshold $< 0.3$).

## 📁 Directory Structure
```text
├── .env                  # Local sensitive API keys (Git-ignored)
├── .gitignore            # Specifying files to exclude from source control
├── app.py                # Main Streamlit application containing the RAG pipeline
├── requirements.txt      # Production dependencies
├── docs/                 # SurenTech knowledge base markdown assets
└── agentic-brain/        # Project blueprint and operational metrics