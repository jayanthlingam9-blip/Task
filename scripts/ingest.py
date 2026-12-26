import sys

from app.ingestion.pipeline import ingest_documents


def main() -> int:
    try:
        stats = ingest_documents()
    except Exception as error:
        print(f"Ingestion failed: {error}", file=sys.stderr)
        return 1

    print("Ingestion complete")
    print(f"Files processed: {stats['files_processed']}")
    print(f"Documents loaded: {stats['documents_loaded']}")
    print(f"Chunks created: {stats['chunks_created']}")
    print(f"Chunks stored: {stats['chunks_stored']}")

    unsupported_files = stats["unsupported_files"]
    if unsupported_files:
        print(f"Unsupported files: {unsupported_files}")
    else:
        print("Unsupported files: none")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())