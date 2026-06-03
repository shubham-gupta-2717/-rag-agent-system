from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def chunk_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    raw_chunks = splitter.split_text(text)

    documents = []

    for idx, chunk in enumerate(raw_chunks):

        doc = Document(
            page_content=chunk,
            metadata={
                "chunk_id": idx
            }
        )

        documents.append(doc)

    return documents