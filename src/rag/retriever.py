"""
Retriever Component
Orchestrates the retrieval process from vector stores
"""

from typing import List, Dict, Any, Optional
from .vector_store import VectorStoreManager
from .embeddings import EmbeddingManager


class Retriever:
    """
    Retrieves relevant context from vector store based on queries.
    """

    def __init__(
        self,
        vector_store: VectorStoreManager,
        embedding_manager: EmbeddingManager,
        top_k: int = 5,
        similarity_threshold: float = 0.0
    ):
        """
        Initialize Retriever.

        Args:
            vector_store: Vector store instance
            embedding_manager: Embedding manager instance
            top_k: Number of results to retrieve
            similarity_threshold: Minimum similarity score
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Query string
            top_k: Number of results (overrides default)
            filters: Metadata filters

        Returns:
            List of retrieved documents with metadata and scores
        """
        k = top_k or self.top_k

        # Generate query embedding
        query_embedding = self.embedding_manager.embed(query)

        # Search vector store
        results = self.vector_store.search(
            query_embedding=query_embedding,
            n_results=k,
            where=filters
        )

        # Format results
        retrieved_docs = []
        for i, doc in enumerate(results["documents"][0]):
            distance = results["distances"][0][i]

            # Convert distance to similarity score (for cosine distance)
            # ChromaDB returns distances, lower is better
            similarity = 1 - distance if distance < 1 else 0

            # Apply similarity threshold
            if similarity >= self.similarity_threshold:
                retrieved_docs.append({
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": similarity,
                    "distance": distance,
                    "rank": i + 1
                })

        return retrieved_docs

    def retrieve_with_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        format_type: str = "concat"
    ) -> str:
        """
        Retrieve documents and format as context string.

        Args:
            query: Query string
            top_k: Number of results
            filters: Metadata filters
            format_type: 'concat' or 'numbered'

        Returns:
            Formatted context string
        """
        docs = self.retrieve(query, top_k, filters)

        if format_type == "numbered":
            context_parts = []
            for i, doc in enumerate(docs, 1):
                source = doc["metadata"].get("source", "Unknown")
                context_parts.append(f"[{i}] (Source: {source}, Score: {doc['score']:.3f})\n{doc['text']}")
            return "\n\n".join(context_parts)
        else:
            # Simple concatenation
            return "\n\n".join([doc["text"] for doc in docs])

    def retrieve_with_reranking(
        self,
        query: str,
        initial_k: int = 20,
        final_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve with two-stage retrieval (retrieve more, then rerank).

        Args:
            query: Query string
            initial_k: Initial number of results to retrieve
            final_k: Final number after reranking
            filters: Metadata filters

        Returns:
            Reranked documents
        """
        final_k = final_k or self.top_k

        # First stage: retrieve more documents
        initial_docs = self.retrieve(query, top_k=initial_k, filters=filters)

        # Second stage: rerank based on query similarity
        # For simplicity, we'll just use the existing scores
        # In production, you might use a cross-encoder here
        reranked = sorted(initial_docs, key=lambda x: x["score"], reverse=True)

        return reranked[:final_k]

    def get_stats(self) -> Dict[str, Any]:
        """Get retriever statistics."""
        return {
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "vector_store_count": self.vector_store.count(),
            "embedding_model": self.embedding_manager.get_model_info()
        }
