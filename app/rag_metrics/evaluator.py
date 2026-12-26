import json
import math
from numbers import Real
from statistics import fmean
from typing import TypedDict

from langchain_groq import ChatGroq
from ragas import aevaluate
from ragas.dataset_schema import EvaluationDataset, EvaluationResult

from app.config import PROJECT_ROOT, settings
from app.rag_metrics.metrics import create_ragas_metrics


class EvaluationSample(TypedDict):
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str


_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def _validate_dataset(dataset: list[EvaluationSample]) -> None:
    if not isinstance(dataset, list):
        raise TypeError("dataset must be a list of evaluation samples.")
    if not dataset:
        raise ValueError("dataset must contain at least one evaluation sample.")

    required_fields = {"question", "answer", "contexts", "ground_truth"}
    for index, sample in enumerate(dataset):
        if not isinstance(sample, dict):
            raise TypeError(f"Sample {index} must be a dictionary.")

        missing_fields = required_fields - sample.keys()
        if missing_fields:
            raise ValueError(
                f"Sample {index} is missing required fields: "
                f"{', '.join(sorted(missing_fields))}."
            )

        for field in ("question", "answer", "ground_truth"):
            value = sample[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Sample {index} field '{field}' must be a non-empty string."
                )

        contexts = sample["contexts"]
        if (
            not isinstance(contexts, list)
            or not contexts
            or any(
                not isinstance(context, str) or not context.strip()
                for context in contexts
            )
        ):
            raise ValueError(
                f"Sample {index} field 'contexts' must be a non-empty list "
                "of non-empty strings."
            )


def _aggregate_scores(
    result: EvaluationResult,
    sample_count: int,
) -> dict[str, float]:
    if len(result.scores) != sample_count:
        raise ValueError(
            f"RAGAS returned {len(result.scores)} score rows for "
            f"{sample_count} evaluation samples."
        )

    averages = {}
    for metric_name in _METRIC_NAMES:
        values = []
        for index, row in enumerate(result.scores):
            if not isinstance(row, dict):
                raise ValueError(
                    f"RAGAS returned an invalid score row for sample {index}."
                )

            value = row.get(metric_name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(
                    f"RAGAS returned a missing or invalid '{metric_name}' "
                    f"score for sample {index}."
                )

            score = float(value)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"RAGAS returned an out-of-range '{metric_name}' "
                    f"score for sample {index}."
                )
            values.append(score)

        averages[metric_name] = fmean(values)

    return averages


async def evaluate_dataset(
    dataset: list[EvaluationSample],
) -> dict[str, dict[str, float]]:
    _validate_dataset(dataset)

    if settings.groq_api_key is None:
        raise ValueError(
            "Groq API key is not configured. "
            "Set GROQ_API_KEY in the environment or .env file."
        )

    ragas_dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": sample["question"],
                "response": sample["answer"],
                "retrieved_contexts": sample["contexts"],
                "reference": sample["ground_truth"],
            }
            for sample in dataset
        ]
    )
    chat_model = ChatGroq(
        model=settings.llm_model_name,
        api_key=settings.groq_api_key.get_secret_value(),
    )
    metrics = create_ragas_metrics(chat_model)
    result = await aevaluate(
        dataset=ragas_dataset,
        metrics=metrics,
        raise_exceptions=True,
        show_progress=False,
    )
    if not isinstance(result, EvaluationResult):
        raise TypeError("RAGAS returned an unexpected evaluation result type.")

    evaluation_results = {
        "evaluation": _aggregate_scores(result, len(dataset))
    }
    output_directory = PROJECT_ROOT / "outputs"
    output_directory.mkdir(parents=True, exist_ok=True)
    output_file = output_directory / "ragas_metrics.json"
    with output_file.open("w", encoding="utf-8") as file:
        json.dump(
            evaluation_results,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    return evaluation_results
