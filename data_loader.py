import os
import pypdf
from google import genai
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"

splitter = SentenceSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


def load_and_chunk_pdf(path: str):
    print(f"PDF Path: {path}")
    print(f"Exists: {os.path.exists(path)}")

    print("Reading PDF...")
    reader = pypdf.PdfReader(path)

    texts = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            texts.append(text)
            print(f"Page {i + 1}: {len(text)} chars")

    print(f"Found {len(texts)} text pages")

    if not texts:
        raise ValueError("No text extracted from PDF")

    chunks = []
    for i, text in enumerate(texts):
        print(f"Chunking page {i + 1}")
        page_chunks = splitter.split_text(text)
        chunks.extend(page_chunks)

    print(f"Total chunks: {len(chunks)}")
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    embeddings = []
    for i, text in enumerate(texts):
        print(f"Embedding chunk {i+1}/{len(texts)}...")
        response = client.models.embed_content(
            model=EMBED_MODEL,
            contents=text
        )
        embeddings.append(response.embeddings[0].values)
    return embeddings