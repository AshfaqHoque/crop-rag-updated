"""Fetch AIS web-search results when local retrieval has no relevant context."""

import asyncio

from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.pipeline.state import PipelineState
from app.services.retrieval.vector_store import similarity_search

logger = get_logger(__name__)


async def web_search(state: PipelineState) -> PipelineState:
    query = state.get("rewritten_query") or state.get("raw_query", "")
    settings = get_settings()
    results = await asyncio.to_thread(
        similarity_search,
        query,
        k=settings.web_search_limit,
        collection_name=settings.chroma_ais_collection,
    )

    documents = []
    for document, _score in results:
        metadata = {**document.metadata, "source": "web_search"}
        documents.append(
            Document(page_content=document.page_content, metadata=metadata)
        )

    logger.info("web_search results=%d query=%r", len(documents), query)
    return {"compressed_documents": documents}
