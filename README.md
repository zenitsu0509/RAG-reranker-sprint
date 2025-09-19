# Industrial Safety Q&A Service

This project implements a small, reproducible question-answering service over a set of public industrial and machine safety PDFs. It demonstrates a baseline similarity search and a hybrid reranker, with clear before/after comparisons.

## Features
- **Data Ingestion:** Extracts text from 20 public PDFs, splits into paragraph-sized chunks, and stores in SQLite.
- **Embeddings:** Uses the free local model `all-MiniLM-L6-v2` for chunk embeddings.
- **Search:** Baseline cosine similarity search with FAISS.
- **Reranker:** Hybrid reranker combining vector score and BM25 keyword score.
- **API:** FastAPI endpoint `/ask` for extractive, cited answers.
- **Evaluation:** Script to compare baseline and reranked results on 8 sample questions.

## Setup
1. **Clone or download the project.**
2. **Unzip `industrial-safety-pdfs.zip` in the project root.**
3. **Create and activate a Python virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/Scripts/activate  # On Windows
   ```
4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   # Or manually: fastapi uvicorn pypdf sentence-transformers faiss-cpu rank_bm25 numpy pydantic cryptography requests
   ```

## Usage
1. **Ingest and chunk the PDFs:**
   ```bash
   python ingest.py
   ```
2. **Build the FAISS index:**
   ```bash
   python build_index.py
   ```
3. **Start the FastAPI server:**
   ```bash
   python main.py
   ```
4. **Run the evaluation script:**
   ```bash
   python evaluate.py
   ```

## API Example
POST `/ask`
```json
{
  "q": "What are the hazards associated with industrial robots?",
  "k": 5,
  "mode": "hybrid"
}
```
Returns:
- `answer`: Extractive answer or abstain reason
- `contexts[]`: Top chunks with scores and citations
- `reranker_used`: Whether reranking was applied

## Project Structure
- `ingest.py` — PDF extraction, chunking, and SQLite storage
- `build_index.py` — Embedding and FAISS index creation
- `search.py` — Baseline and hybrid search logic
- `main.py` — FastAPI Q&A endpoint
- `evaluate.py` — Evaluation and comparison script
- `sources.json` — Metadata for all PDFs
- `pdfs/` — Folder containing all PDF files

## Constraints
- **No paid APIs. CPU only.**
- **Extractive answers with citations.**
- **Repeatable outputs (seeded where relevant).**

## Learnings
- Hybrid reranking (vector + BM25) consistently improves answer relevance.
- Extractive answers are grounded in real document chunks, with clear citations.
- The system abstains when confidence is low, ensuring honest results.

---
