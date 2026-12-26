import hashlib
import json

from app.chunking.chunker import chunk_documents
from app.config import PROJECT_ROOT
from app.ingestion.cleaner import clean_documents
from app.ingestion.loader import load_document
from app.vector_store import add_documents


def ingest_documents() -> dict[str, int | list[str]]:
    documents_directory = PROJECT_ROOT / "data"
    if not documents_directory.is_dir():
        raise FileNotFoundError(
            f"Documents directory not found: {documents_directory}"
        )

    supported_extensions = {".pdf", ".docx"}
    supported_files = []
    unsupported_files = []

    for path in sorted(documents_directory.iterdir()):
        if not path.is_file():
            continue

        if path.suffix.lower() in supported_extensions:
            supported_files.append(path)
        else:
            unsupported_files.append(path.name)

    documents = []
    for path in supported_files:
        documents.extend(load_document(path))

    cleaned_documents = clean_documents(documents)
    chunks = chunk_documents(cleaned_documents)

    chunk_records = []
    source_occurrences = {}
    for chunk in chunks:
        source = str(
            chunk.metadata.get("source_filename")
            or chunk.metadata.get("source")
            or ""
        )
        occurrence = source_occurrences.get(source, 0)
        source_occurrences[source] = occurrence + 1

        identity = json.dumps(
            {
                "source": source,
                "metadata": chunk.metadata,
                "content": chunk.page_content,
                "occurrence": occurrence,
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        chunk_records.append(
            {
                "chunk_id": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                "content": chunk.page_content,
                "metadata": chunk.metadata,
            }
        )

    output_directory = PROJECT_ROOT / "outputs"
    output_directory.mkdir(parents=True, exist_ok=True)
    chunks_file = output_directory / "chunks.json"
    with chunks_file.open("w", encoding="utf-8") as output_file:
        json.dump(chunk_records, output_file, ensure_ascii=False, indent=4)

    stored_ids = add_documents(chunks)

    return {
        "files_processed": len(supported_files),
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "chunks_stored": len(stored_ids),
        "unsupported_files": unsupported_files,
    }