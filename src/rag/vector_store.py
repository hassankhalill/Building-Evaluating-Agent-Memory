"""
Vector Store Manager
Handles vector storage and retrieval using ChromaDB
"""

import os
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
from pathlib import Path
import json


class VectorStoreManager:
    """
    Manages vector storage using ChromaDB.
    Supports adding documents, searching, and metadata filtering.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "data/vector_store",
        embedding_function: Optional[Any] = None
    ):
        """
        Initialize Vector Store Manager.

        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist the database
            embedding_function: Optional custom embedding function
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Create directory if it doesn't exist
        Path(persist_directory).mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_directory)

        # Get or create collection
        if embedding_function:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=embedding_function
            )
        else:
            self.collection = self.client.get_or_create_collection(
                name=collection_name
            )

    def add_documents(
        self,
        documents: List[str],
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None
    ) -> None:
        """
        Add documents to the vector store.

        Args:
            documents: List of document texts
            embeddings: Optional pre-computed embeddings
            metadatas: Optional metadata for each document
            ids: Optional custom IDs for documents
        """
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(documents))]

        # Ensure metadatas are JSON-serializable
        if metadatas:
            clean_metadatas = []
            for meta in metadatas:
                clean_meta = {}
                for key, value in meta.items():
                    # Convert non-serializable types to strings
                    if isinstance(value, (str, int, float, bool)) or value is None:
                        clean_meta[key] = value
                    else:
                        clean_meta[key] = str(value)
                clean_metadatas.append(clean_meta)
            metadatas = clean_metadatas

        if embeddings:
            self.collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
        else:
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )

    def search(
        self,
        query_text: Optional[str] = None,
        query_embedding: Optional[List[float]] = None,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Search for similar documents.

        Args:
            query_text: Query text (if not using query_embedding)
            query_embedding: Query embedding vector
            n_results: Number of results to return
            where: Metadata filters
            where_document: Document content filters

        Returns:
            Search results with documents, distances, and metadatas
        """
        if query_embedding:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where,
                where_document=where_document
            )
        elif query_text:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where=where,
                where_document=where_document
            )
        else:
            raise ValueError("Either query_text or query_embedding must be provided")

        return results

    def get_by_ids(self, ids: List[str]) -> Dict[str, Any]:
        """
        Get documents by their IDs.

        Args:
            ids: List of document IDs

        Returns:
            Documents and their metadata
        """
        return self.collection.get(ids=ids)

    def update_documents(
        self,
        ids: List[str],
        documents: Optional[List[str]] = None,
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Update existing documents.

        Args:
            ids: Document IDs to update
            documents: New document texts
            embeddings: New embeddings
            metadatas: New metadata
        """
        self.collection.update(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def delete_documents(self, ids: List[str]) -> None:
        """
        Delete documents by IDs.

        Args:
            ids: List of document IDs to delete
        """
        self.collection.delete(ids=ids)

    def count(self) -> int:
        """Get the number of documents in the collection."""
        return self.collection.count()

    def reset(self) -> None:
        """Delete all documents from the collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        return {
            "collection_name": self.collection_name,
            "document_count": self.count(),
            "persist_directory": self.persist_directory
        }


class FAISSVectorStore:
    """
    Alternative vector store using FAISS.
    Useful for very large-scale retrieval.
    """

    def __init__(
        self,
        dimension: int,
        index_path: str = "data/faiss_index",
        metric: str = "cosine"
    ):
        """
        Initialize FAISS Vector Store.

        Args:
            dimension: Embedding dimension
            index_path: Path to save/load index
            metric: Distance metric ('cosine' or 'l2')
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss not installed. Install with: pip install faiss-cpu")

        self.dimension = dimension
        self.index_path = index_path
        self.metric = metric

        Path(index_path).parent.mkdir(parents=True, exist_ok=True)

        # Initialize index
        if metric == "cosine":
            # Normalize vectors for cosine similarity
            self.index = faiss.IndexFlatIP(dimension)
        else:
            self.index = faiss.IndexFlatL2(dimension)

        # Metadata storage
        self.documents = []
        self.metadatas = []

        # Load existing index if available
        self._load()

    def add_documents(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Add documents to FAISS index.

        Args:
            documents: List of document texts
            embeddings: Document embeddings
            metadatas: Optional metadata
        """
        import numpy as np

        if metadatas is None:
            metadatas = [{}] * len(documents)

        embeddings_array = np.array(embeddings).astype('float32')

        # Normalize for cosine similarity
        if self.metric == "cosine":
            faiss.normalize_L2(embeddings_array)

        self.index.add(embeddings_array)
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)

        self._save()

    def search(
        self,
        query_embedding: List[float],
        n_results: int = 5
    ) -> Dict[str, Any]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            n_results: Number of results

        Returns:
            Search results
        """
        import numpy as np

        query_array = np.array([query_embedding]).astype('float32')

        if self.metric == "cosine":
            faiss.normalize_L2(query_array)

        distances, indices = self.index.search(query_array, n_results)

        results = {
            "documents": [[self.documents[i] for i in indices[0] if i < len(self.documents)]],
            "distances": [distances[0].tolist()],
            "metadatas": [[self.metadatas[i] for i in indices[0] if i < len(self.metadatas)]]
        }

        return results

    def _save(self) -> None:
        """Save index and metadata to disk."""
        import faiss

        # Save FAISS index
        faiss.write_index(self.index, f"{self.index_path}.index")

        # Save metadata
        metadata = {
            "documents": self.documents,
            "metadatas": self.metadatas,
            "dimension": self.dimension,
            "metric": self.metric
        }
        with open(f"{self.index_path}.meta", "w") as f:
            json.dump(metadata, f)

    def _load(self) -> None:
        """Load index and metadata from disk."""
        import faiss

        if os.path.exists(f"{self.index_path}.index"):
            self.index = faiss.read_index(f"{self.index_path}.index")

            with open(f"{self.index_path}.meta", "r") as f:
                metadata = json.load(f)
                self.documents = metadata["documents"]
                self.metadatas = metadata["metadatas"]

    def count(self) -> int:
        """Get number of documents."""
        return len(self.documents)

    def reset(self) -> None:
        """Clear the index."""
        import faiss

        if self.metric == "cosine":
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            self.index = faiss.IndexFlatL2(self.dimension)

        self.documents = []
        self.metadatas = []
        self._save()
