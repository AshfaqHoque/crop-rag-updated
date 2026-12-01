import json
from pathlib import Path

from app.ingestion.load_ais_data import ingest_documents, load_ais_documents


def test_load_ais_documents_keeps_each_full_article_as_one_document(tmp_path: Path):
    source = tmp_path / "ais.json"
    content = "Rice advice for farmers. " * 200
    source.write_text(
        json.dumps(
            [
                {
                    "url": "https://ais.gov.bd/pages/article",
                    "title": "Rice guidance",
                    "content": content,
                }
            ]
        ),
        encoding="utf-8",
    )

    documents = load_ais_documents(source)

    assert len(content) > 2000
    assert len(documents) == 1
    assert documents[0].page_content == (
        "Title: Rice guidance\n"
        "Source: https://ais.gov.bd/pages/article\n\n"
        f"{content}"
    )
    assert documents[0].metadata["url"] == "https://ais.gov.bd/pages/article"


def test_ingest_documents_uses_dedicated_ais_collection_and_batches(monkeypatch, tmp_path):
    calls = []

    class FakeStore:
        def add_documents(self, documents, *, ids):
            calls.append((documents, ids))

    monkeypatch.setattr(
        "app.ingestion.load_ais_data.get_settings",
        lambda: type("Settings", (), {"chroma_ais_collection": "ais_knowledge_base"})(),
    )
    monkeypatch.setattr(
        "app.ingestion.load_ais_data.get_vector_store",
        lambda collection_name: calls.append(collection_name) or FakeStore(),
    )
    source = tmp_path / "ais.json"
    source.write_text(
        json.dumps(
            [{"url": "https://ais.gov.bd/article", "title": "Title", "content": "AIS content"}]
        ),
        encoding="utf-8",
    )
    documents = load_ais_documents(source)

    assert ingest_documents(documents, batch_size=1) == 1
    assert calls[0] == "ais_knowledge_base"
    assert calls[1][1] == [documents[0].metadata["chunk_id"]]
