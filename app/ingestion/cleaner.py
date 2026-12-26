import re

from langchain_core.documents import Document


def clean_documents(documents: list[Document]) -> list[Document]:
    cleaned_documents = []

    for document in documents:
        text = document.page_content.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        cleaned_documents.append(
            Document(
                page_content=text,
                metadata=document.metadata.copy(),
                id=document.id,
            )
        )

    return cleaned_documents