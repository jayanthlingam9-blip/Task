from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config import settings
from app.embeddings.embedder import embed_query as embed_query_text
from app.embeddings.embedder import embed_texts


class _EmbeddingAdapter(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        return embed_query_text(text)


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name="rag_documents",
        embedding_function=_EmbeddingAdapter(),
        persist_directory=str(settings.vector_store_directory),
    )


def add_documents(documents: list[Document]) -> list[str]:
    if not documents:
        return []

    return get_vector_store().add_documents(documents)