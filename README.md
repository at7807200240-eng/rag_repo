# 📄 Local RAG Pipeline for PDF Q&A

A Retrieval-Augmented Generation (RAG) system that lets you upload a PDF and ask natural-language questions about its contents — powered by Google Gemini for embeddings/generation, Qdrant as the vector store, and Inngest for reliable background job orchestration.

Built and tested end-to-end locally, including ingestion and querying of academic papers (e.g. *"Attention Is All You Need"*).

---

## ✨ Features

- **PDF ingestion** — extracts text page-by-page and splits it into overlapping chunks for better retrieval context.
- **Semantic search** — embeds text using Gemini's `gemini-embedding-001` model and stores vectors in Qdrant.
- **Question answering** — retrieves the most relevant chunks for a query and generates a grounded answer using `gemini-2.5-flash`.
- **Background job processing** — ingestion and querying run as durable, retryable steps via Inngest, decoupling the UI from long-running work.
- **Simple web UI** — built with Streamlit for uploading PDFs and asking questions interactively.

---

## 🧱 Tech Stack

| Layer            | Tool                              |
|-------------------|-----------------------------------|
| Backend API        | FastAPI                          |
| Job orchestration   | Inngest                          |
| Vector database     | Qdrant                           |
| Embeddings & LLM    | Google Gemini API                |
| Text chunking       | LlamaIndex `SentenceSplitter`    |
| PDF parsing         | pypdf                            |
| Frontend            | Streamlit                        |

---

## 🔄 How It Works

**Ingestion pipeline**
1. User uploads a PDF via the Streamlit app.
2. An `rag/ingest_pdf` event is sent to Inngest.
3. A background function extracts text from the PDF, splits it into chunks (1000 chars, 200 overlap), and embeds each chunk with Gemini.
4. Embeddings + metadata (source, chunk text) are upserted into a Qdrant collection.

**Query pipeline**
1. User submits a question via the Streamlit app.
2. An `rag/query_pdf` event is sent to Inngest.
3. The question is embedded and used to search Qdrant for the top-k most relevant chunks.
4. Retrieved chunks are passed as context to `gemini-2.5-flash`, which generates a concise, grounded answer.
5. The answer and its sources are returned to the UI.

---

## 📂 Project Structure

```
├── main.py              # FastAPI app + Inngest functions (ingest & query)
├── data_loader.py        # PDF text extraction, chunking, and embedding
├── vector_db.py           # Qdrant client wrapper (upsert & search)
├── custom_types.py         # Pydantic models for structured data between steps
├── streamlit_app.py         # Streamlit frontend (upload PDF + ask questions)
├── test_pdf.py                # Quick script to test Gemini embedding calls
└── pyproject.toml               # Project dependencies
```

---

## ⚙️ Setup & Run Locally

### Prerequisites
- Python 3.14+
- [Qdrant](https://qdrant.tech/) running locally (e.g. via Docker: `docker run -p 6333:6333 qdrant/qdrant`)
- [Inngest Dev Server](https://www.inngest.com/docs/dev-server) running locally
- A Google Gemini API key

### 1. Install dependencies
```bash
uv sync
```

### 2. Set environment variables
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Start the services
Run each in a separate terminal:

```bash
# Start Qdrant (if using Docker)
docker run -p 6333:6333 qdrant/qdrant

# Start the Inngest dev server
npx inngest-cli@latest dev

# Start the FastAPI backend
uvicorn main:app --reload

# Start the Streamlit frontend
streamlit run streamlit_app.py
```

### 4. Use it
- Open the Streamlit app in your browser.
- Upload a PDF — ingestion runs automatically in the background.
- Once ingestion completes, ask questions about the document's content.

---

## 📝 Notes

- This is a local/dev setup (`is_production=False` for Inngest). For production, Qdrant Cloud and a hosted Inngest instance would replace the local versions.
- Embeddings use Gemini's `gemini-embedding-001` (3072-dim vectors); answers are generated with `gemini-2.5-flash`.
- Chunking uses a 1000-character window with 200-character overlap to preserve context across chunk boundaries.
