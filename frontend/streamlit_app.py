import streamlit as st

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.chunker import chunk_text

from app.retrieval.embeddings import get_embedding_model
from app.retrieval.vector_store import create_vector_store
from app.retrieval.hybrid_retriever import HybridRetriever
from app.generation.llm import generate_answer
from app.agents.rag_agent import build_graph
from app.memory.conversation_memory import ConversationMemory

from app.retrieval.reranker import Reranker
reranker = Reranker()



st.set_page_config(
    page_title="Agentic RAG System",
    layout="wide"
)

st.title("📚 Agentic RAG System")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

if uploaded_file:

    with open("data/temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully.")

    with st.spinner("Processing PDF..."):

        text = load_pdf("data/temp.pdf")

        chunks = chunk_text(text)

        embeddings = get_embedding_model()

        vector_db = create_vector_store(
            chunks,
            embeddings
        )

        retriever = HybridRetriever(
            vector_db,
            chunks
        )
        graph = build_graph(
            retriever,
            reranker,
            generate_answer
        )
        memory = ConversationMemory()
        
    st.success("RAG pipeline ready.")

    question = st.text_input(
        "Ask a question about the PDF"
    )

    if question:

        with st.spinner("Generating answer..."):

            memory_context = memory.get_context()

            result = graph.invoke({
                "question": question,
                "memory_context": memory_context
            })

            answer = result["answer"]
            memory.add_message(
                "User",
                question
            )

            memory.add_message(
                "Assistant",
                answer
            )

            docs = result["documents"]

            st.subheader("Answer")

            st.write(answer)

            st.subheader("Sources")

            shown_chunks = set()

            for doc in docs:

                chunk_id = doc.metadata.get(
                    "chunk_id"
                )

                if chunk_id not in shown_chunks:

                    st.write(f"Chunk {chunk_id}")

                    shown_chunks.add(chunk_id)