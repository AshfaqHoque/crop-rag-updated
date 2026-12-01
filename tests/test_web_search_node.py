from langchain_core.documents import Document

from app.services.pipeline.nodes import web_search as web_search_module


async def test_web_search_retrieves_from_ais_collection(monkeypatch):
    calls = {}
    retrieved = Document(
        page_content="Title: Rice cultivation\nSource: https://ais.gov.bd/rice\n\nRice guidance",
        metadata={
            "chunk_id": "ais-rice-0",
            "source": "ais.gov.bd",
            "url": "https://ais.gov.bd/rice",
            "title": "Rice cultivation",
        },
    )

    def search(query, *, k, collection_name):
        calls.update(query=query, k=k, collection_name=collection_name)
        return [(retrieved, 0.1)]

    monkeypatch.setattr(web_search_module, "similarity_search", search)
    monkeypatch.setattr(
        web_search_module,
        "get_settings",
        lambda: type(
            "Settings",
            (),
            {"web_search_limit": 5, "chroma_ais_collection": "ais_knowledge_base"},
        )(),
    )

    result = await web_search_module.web_search(
        {"raw_query": "rice spacing", "rewritten_query": "rice seedling spacing"}
    )

    assert calls == {
        "query": "rice seedling spacing",
        "k": 5,
        "collection_name": "ais_knowledge_base",
    }
    assert len(result["compressed_documents"]) == 1
    document = result["compressed_documents"][0]
    assert "Title: Rice cultivation" in document.page_content
    assert "Source: https://ais.gov.bd/rice" in document.page_content
    assert document.metadata == {**retrieved.metadata, "source": "web_search"}
