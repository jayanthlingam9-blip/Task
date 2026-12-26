from functools import lru_cache

from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    try:
        return SentenceTransformer(_MODEL_NAME)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"Could not load the Sentence Transformers model '{_MODEL_NAME}'. "
            "Check that it is available locally or that the first download can complete."
        ) from error


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not isinstance(texts, list):
        raise TypeError("texts must be a list of strings.")
    if not texts:
        return []

    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"Text at index {index} must be a string.")
        if not text.strip():
            raise ValueError(f"Text at index {index} must not be empty.")

    embeddings = _get_model().encode(texts, normalize_embeddings=True)
    return embeddings.tolist()


def embed_query(text: str) -> list[float]:
    if not isinstance(text, str):
        raise TypeError("Query must be a string.")
    if not text.strip():
        raise ValueError("Query must not be empty.")

    embedding = _get_model().encode([text], normalize_embeddings=True)[0]
    return embedding.tolist()