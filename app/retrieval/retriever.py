from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.config.settings import (
    QDRANT_PATH,
    COLLECTION_NAME
)

def get_retriever(vector_store):

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 5}
    )

    return retriever