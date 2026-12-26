from copy import copy

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.metrics.base import Metric

from app.embeddings.embedder import embed_query, embed_texts


class _LocalSentenceTransformerEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        return embed_query(text)


def create_ragas_metrics(chat_model: BaseChatModel) -> list[Metric]:
    ragas_llm = LangchainLLMWrapper(chat_model)
    ragas_embeddings = LangchainEmbeddingsWrapper(
        _LocalSentenceTransformerEmbeddings()
    )

    metrics = [
        copy(faithfulness),
        copy(answer_relevancy),
        copy(context_precision),
        copy(context_recall),
    ]
    for metric in metrics:
        metric.llm = ragas_llm
    metrics[1].embeddings = ragas_embeddings

    return metrics
