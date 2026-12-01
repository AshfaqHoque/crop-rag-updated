"""Load crawled AIS articles from JSON into a dedicated Chroma collection.

Run:
    python -m app.ingestion.load_ais_data
    python -m app.ingestion.load_ais_data --reset
"""
import argparse
import hashlib
import json
from pathlib import Path

from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.services.retrieval.vector_store import get_vector_store

logger = get_logger(__name__)

def load_ais_documents(path: Path) -> list[Document]:
    """Parse each crawled AIS URL into one stable Chroma document."""
    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of AIS articles in {path}")

    documents = []
    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            logger.warning("Skipping AIS record %d: expected an object", record_index)
            continue

        url = record.get("url")
        title = record.get("title", "")
        content = record.get("content")
        if (
            not isinstance(url, str)
            or not url.strip()
            or not isinstance(content, str)
            or not content.strip()
        ):
            logger.warning("Skipping AIS record %d: missing URL or content", record_index)
            continue
        if not isinstance(title, str):
            title = ""

        url = url.strip()
        title = title.strip()
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        chunk_id = f"ais_{url_hash}"
        heading = f"Title: {title}\nSource: {url}\n\n" if title else f"Source: {url}\n\n"
        metadata = {
            "chunk_id": chunk_id,
            "source": "ais.gov.bd",
            "url": url,
        }
        if title:
            metadata["title"] = title
        documents.append(
            Document(page_content=f"{heading}{content}", metadata=metadata)
        )

    return documents


def reset_collection() -> None:
    """Delete the AIS collection before a clean re-ingestion."""
    collection_name = get_settings().chroma_ais_collection
    get_vector_store(collection_name).delete_collection()
    get_vector_store.cache_clear()


def ingest_documents(documents: list[Document], batch_size: int = 64) -> int:
    """Embed and upsert documents into the dedicated AIS collection."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not documents:
        logger.warning("No valid AIS articles to ingest")
        return 0

    collection_name = get_settings().chroma_ais_collection
    store = get_vector_store(collection_name)
    total = 0
    for offset in range(0, len(documents), batch_size):
        batch = documents[offset : offset + batch_size]
        ids = [document.metadata["chunk_id"] for document in batch]
        store.add_documents(batch, ids=ids)
        total += len(batch)
        logger.info("Ingested %d/%d AIS articles", total, len(documents))
    return total


def ingest(path: Path, batch_size: int = 64) -> int:
    return ingest_documents(load_ais_documents(path), batch_size=batch_size)


def main() -> None:
    configure_logging()
    settings = get_settings()

    parser = argparse.ArgumentParser(description="Load crawled AIS articles into Chroma")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/ais_data.json"),
        help="Path to the crawler's JSON output",
    )
    parser.add_argument("--reset", action="store_true", help="Wipe the AIS collection first")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    documents = load_ais_documents(args.input)
    if args.reset:
        reset_collection()

    count = ingest_documents(documents, batch_size=args.batch_size)
    logger.info(
        "Done. Ingested %d AIS articles into collection '%s'",
        count,
        settings.chroma_ais_collection,
    )


if __name__ == "__main__":
    main()
