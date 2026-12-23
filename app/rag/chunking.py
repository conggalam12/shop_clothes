"""RAG step 3: split Markdown documents by heading, then by length.

FAQs, products and categories are already short, so each record is a single chunk.
"""
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

LONG_TYPES = {"policy", "guide"}


def chunk_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    by_header = MarkdownHeaderTextSplitter([("##", "section"), ("###", "subsection")])
    by_length = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for doc in documents:
        if doc.metadata["type"] not in LONG_TYPES:
            chunks.append(doc)
            continue
        index = 0
        for section in by_header.split_text(doc.page_content):
            heading = " > ".join([doc.metadata["title"], *section.metadata.values()])
            for piece in by_length.split_text(section.page_content):
                if piece.lstrip("# ").strip() == doc.metadata["title"]:
                    continue  # heading only, no content
                # Prepend the heading so the chunk still makes sense on its own.
                chunks.append(Document(
                    id=f"{doc.id}-{index}", page_content=f"{heading}\n{piece}",
                    metadata={**doc.metadata, "section": section.metadata.get("section", "")},
                ))
                index += 1
    return chunks
