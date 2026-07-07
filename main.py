import logging
import uuid
import os

from fastapi import FastAPI
import inngest
import inngest.fast_api
from dotenv import load_dotenv

from data_loader import load_and_chunk_pdf, embed_texts, client
from vector_db import QdrantStorage
from custom_types import RAGQueryResults, RAGSearchResults, RAGUpsertResult, RAGChunkAndSrc

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag-app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        print(f"Loading PDF from: {pdf_path}")
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        print(f"Embedding {len(chunks)} chunks...")
        vecs = embed_texts(chunks)
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
        print("Upserting to Qdrant...")
        QdrantStorage().upsert(ids, vecs, payloads)
        return RAGUpsertResult(ingested=len(chunks))

    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf")
)
async def rag_query_pdf(ctx: inngest.Context):
    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))
    print(f"Question: {question}, top_k: {top_k}")

    def _search() -> RAGSearchResults:
        print("Embedding question...")
        vecs = embed_texts([question])
        print(f"Got embedding, length: {len(vecs[0])}")
        store = QdrantStorage()
        print("Searching Qdrant...")
        found = store.search(vecs[0], top_k)
        print(f"Found {len(found['contexts'])} contexts")
        return RAGSearchResults(
            contexts=found["contexts"],
            sources=found["sources"]
        )

    def _answer(found: RAGSearchResults) -> RAGQueryResults:
        print("Generating answer...")
        context_block = "\n\n".join(f"- {c}" for c in found.contexts)
        prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer concisely using only the context above."
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        answer = response.text.strip()
        print(f"Answer generated: {answer[:100]}")
        return RAGQueryResults(
            answer=answer,
            sources=found.sources,
            num_contexts=len(found.contexts)
        )

    found = await ctx.step.run(
        "embed-and-search",
        _search,
        output_type=RAGSearchResults
    )

    result = await ctx.step.run(
        "llm-answer",
        lambda: _answer(found),
        output_type=RAGQueryResults
    )

    return result.model_dump()


app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf])