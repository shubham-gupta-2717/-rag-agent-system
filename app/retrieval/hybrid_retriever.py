from rank_bm25 import BM25Okapi

class HybridRetriever:

    def __init__(self, vector_store, documents):

        self.vector_store = vector_store

        self.documents = documents

        self.text_chunks = [
            doc.page_content for doc in documents
        ]

        tokenized_docs = [
            chunk.split() for chunk in self.text_chunks
        ]

        self.bm25 = BM25Okapi(tokenized_docs)

    def retrieve(self, query, k=5):

        # VECTOR SEARCH
        vector_results = self.vector_store.similarity_search(
            query,
            k=k
        )

        # BM25 SEARCH
        tokenized_query = query.split()

        bm25_scores = self.bm25.get_scores(
            tokenized_query
        )

        bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:k]

        bm25_results = [
            self.documents[i]
            for i in bm25_indices
        ]

        # COMBINE RESULTS
        combined = []

        seen = set()

        for doc in vector_results + bm25_results:

            content = doc.page_content

            if content not in seen:

                combined.append(doc)

                seen.add(content)

        return combined[:k]