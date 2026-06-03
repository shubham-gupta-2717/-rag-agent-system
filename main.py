from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_text

from app.retrieval.embeddings import get_embedding_model
from app.retrieval.vector_store import create_vector_store
from app.retrieval.retriever import get_retriever

from app.generation.llm import generate_answer

PDF_PATH = "data/sample.pdf"

print("Loading PDF...")
text = load_pdf(PDF_PATH)

print("Chunking text...")
chunks = chunk_text(text)

print(f"Total chunks: {len(chunks)}")

print("Loading embedding model...")
embeddings = get_embedding_model()

print("Creating vector store...")
vector_db = create_vector_store(chunks, embeddings)

print("Creating retriever...")
retriever = get_retriever(vector_db)

print("\nRAG System Ready!")

while True:

    question = input("\nAsk a question: ")

    if question.lower() == "exit":
        break

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )
    sources = []
    
    for doc in docs:

        chunk_id = doc.metadata.get("chunk_id")
        sources.append(f"Chunk {chunk_id}")
    
    answer = generate_answer(context, question)

    print("\nAnswer:\n")
    print(answer)
    print("\nSources:")

    for source in set(sources):
        print(f"- {source}")