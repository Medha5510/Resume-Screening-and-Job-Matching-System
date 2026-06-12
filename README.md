# Resume Screener — AI-Powered ATS with RAG

An AI-powered resume screening and job matching system using Retrieval-Augmented Generation (RAG). Unlike traditional ATS tools that rely on exact keyword matching, it uses semantic search to understand context and identify relevant skills even when phrased differently.

Resumes are parsed, embedded with sentence transformers, and stored in a FAISS vector database. A job description is embedded as a query to retrieve relevant resume sections, which are then analyzed by a Groq-hosted LLM (Llama 3.3 70B) to generate ATS scores, highlight skill gaps, and provide actionable feedback via a FastAPI-powered web interface.

---

## Features
- **RAG Pipeline** — resume sections are embedded and stored in a vector store; the most relevant chunks are retrieved using the JD as a query and passed to an LLM for context-aware scoring
- **Semantic Matching** — sentence embeddings match resumes against JDs beyond keyword overlap
- **ATS Scoring** — 0–100 score with section-wise breakdown (Skills, Experience, Education)
- **LLM Feedback** — Groq (Llama 3.3 70B) generates personalized improvement suggestions
- **Multi-resume Ranking** — rank multiple candidates against a single JD 
- **REST API** — FastAPI backend with auto-generated Swagger docs
- **Web UI** — clean dark-themed frontend to upload and visualize results

---

## Tech Stack

| Layer | Technology |
|---|---|
| PDF Parsing | pdfplumber |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector Store | FAISS |
| LLM | Groq API (Llama 3.3 70B) |
| Backend | FastAPI |
| Frontend | HTML / CSS / JavaScript |

---

## Project Structure

```
resume-screener/
├── src/
│   ├── parser.py       # PDF extraction, cleaning, section detection
│   ├── embedder.py     # Embeddings + FAISS vector store + semantic search
│   └── scorer.py       # Groq LLM → ATS score + feedback
├── static/
│   └── index.html      # Frontend UI
├── data/resumes/       # Place resume PDFs here
├── app.py              # FastAPI application
├── main.py             # End-to-end test script
└── .env                # API keys (never commit)
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add Groq API key to .env
GROQ_API_KEY=gsk_your_key_here

# 4. Run the server
uvicorn app:app --reload
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

---

## Usage

**Web UI:** `http://127.0.0.1:8000/ui`

**API Docs:** `http://127.0.0.1:8000/docs`

### Sample Response

```json
{
  "ats_score": 92,
  "matched_skills": ["Python", "PyTorch", "NLP", "LangChain", "RAG"],
  "missing_skills": ["AWS", "MLOps"],
  "section_scores": { "Skills": 95, "Experience": 90, "Education": 85 },
  "feedback": "Strong ML foundation. Add cloud and MLOps skills to strengthen your profile.",
  "verdict": "Strong Match"
}
```

---

## How It Works

```
PDF → Parser → Section Chunks
             → Embedder → FAISS Vector Store
                        → Semantic Search (JD as query)
                                         → Groq LLM → ATS Score + Feedback
```

---

## Notes

- Resumes must be text-based PDFs. Image-based/scanned PDFs won't extract correctly. Export from Overleaf or Google Docs for best results.
- Embedding model downloads automatically on first run (~90MB) and is cached locally.
- Never commit your `.env` file.

---

## Author

**Medha Jha** — B.Tech CS
[github.com/Medha5510](https://github.com/Medha5510)