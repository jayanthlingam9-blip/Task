from pathlib import Path

from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_core.documents import Document


def load_document(file_path: str | Path) -> list[Document]:
    path = Path(file_path)
    file_extension = path.suffix.lower()

    if file_extension not in {".pdf", ".docx"}:
        raise ValueError(
            f"Unsupported file format '{file_extension}'. Supported formats are .pdf and .docx."
        )

    if not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")

    if file_extension == ".pdf":
        loader = PyPDFLoader(str(path))
    else:
        loader = Docx2txtLoader(str(path))

    documents = loader.load()

    for document in documents:
        document.metadata["source_filename"] = path.name

    return documents