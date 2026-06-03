from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_model():

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en"
    )

    return embeddings