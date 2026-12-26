from threading import Lock

from langchain_chroma import Chroma
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from app.vector_store import get_vector_store


_BM25_RETRIEVER: BM25Retriever | None = None
_BM25_DOCUMENT_IDS: tuple[str, ...] | None = None
_BM25_LOCK = Lock()


def _get_bm25_retriever(vector_store: Chroma, top_k: int) -> BM25Retriever:
    global _BM25_RETRIEVER, _BM25_DOCUMENT_IDS

    document_ids = tuple(sorted(vector_store.get(include=[])["ids"]))
    if not document_ids:
        raise ValueError(
            "The Chroma collection is empty. Ingest documents before retrieving."
        )

    with _BM25_LOCK:
        if _BM25_RETRIEVER is None or document_ids != _BM25_DOCUMENT_IDS:
            stored_documents = vector_store.get(
                include=["documents", "metadatas"]
            )
            documents = [
                Document(page_content=text, metadata=metadata or {})
                for text, metadata in zip(
                    stored_documents["documents"],
                    stored_documents["metadatas"],
                )
            ]
            _BM25_RETRIEVER = BM25Retriever.from_documents(documents)
            _BM25_DOCUMENT_IDS = tuple(sorted(stored_documents["ids"]))

        return _BM25_RETRIEVER.model_copy(update={"k": top_k})


def retrieve_documents(
    question: str,
    top_k: int = 4,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
) -> list[Document]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if bm25_weight < 0 or vector_weight < 0 or bm25_weight + vector_weight == 0:
        raise ValueError("Retrieval weights must be non-negative and not both zero.")

    vector_store = get_vector_store()
    bm25_retriever = _get_bm25_retriever(vector_store, top_k)
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[bm25_weight, vector_weight],
    )

    return ensemble_retriever.invoke(question)[:top_k]