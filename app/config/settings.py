from dotenv import load_dotenv
import os

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

MODEL_NAME = "deepseek/deepseek-chat-v3-0324"

QDRANT_PATH = "vector_store"

COLLECTION_NAME = "rag_collection"