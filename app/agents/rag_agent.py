from typing import TypedDict

from langgraph.graph import StateGraph, END


class GraphState(TypedDict):

    question: str

    rewritten_question: str

    documents: list

    answer: str

    memory_context: str


def rewrite_query(state):

    question = state["question"]

    rewritten = f"""
Improve this query for retrieval:

{question}
"""

    return {
        "rewritten_question": rewritten
    }


def retrieve(state, retriever):

    query = state["rewritten_question"]

    docs = retriever.retrieve(query, k=10)

    return {
        "documents": docs
    }


def generate(state, reranker, llm_function):

    question = state["question"]

    docs = state["documents"]

    reranked_docs = reranker.rerank(
        question,
        docs
    )

    context = "\n\n".join(
        [doc.page_content for doc in reranked_docs]
    )

    answer = llm_function(
        context,
        question,
        state["memory_context"]
    )

    return {
        "answer": answer
    }


def build_graph(retriever, reranker, llm_function):

    workflow = StateGraph(GraphState)

    workflow.add_node(
        "rewrite_query",
        rewrite_query
    )

    workflow.add_node(
        "retrieve",
        lambda state: retrieve(
            state,
            retriever
        )
    )

    workflow.add_node(
        "generate",
        lambda state: generate(
            state,
            reranker,
            llm_function
        )
    )

    workflow.set_entry_point(
        "rewrite_query"
    )

    workflow.add_edge(
        "rewrite_query",
        "retrieve"
    )

    workflow.add_edge(
        "retrieve",
        "generate"
    )

    workflow.add_edge(
        "generate",
        END
    )

    return workflow.compile()