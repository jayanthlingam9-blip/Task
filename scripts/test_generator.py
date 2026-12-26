from langchain_core.documents import Document

from app.generator.generator import generate_answer


def main() -> None:
    documents = [
        Document(
            page_content=(
                "Customers may request a refund within 30 days of purchase. "
                "Items must be unused and in their original packaging."
            ),
            metadata={"source_filename": "refund-policy.pdf", "page": 2},
        ),
        Document(
            page_content=(
                "Approved refunds are returned to the original payment method "
                "within 5 to 7 business days."
            ),
            metadata={"source_filename": "refund-guide.docx", "page": 1},
        ),
    ]

    answer = generate_answer(
        "What is the refund window and what conditions apply?",
        documents,
    )
    print(answer)


if __name__ == "__main__":
    main()
