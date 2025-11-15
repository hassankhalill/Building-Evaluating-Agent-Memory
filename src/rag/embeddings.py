"""
Embedding Manager
Handles text embeddings with multiple model configurations
"""

import os
import numpy as np
from typing import List, Dict, Any, Optional, Union
from openai import OpenAI


class EmbeddingManager:
    """
    Manages text embeddings with support for multiple models and configurations.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimensions: Optional[int] = None,
        api_key: Optional[str] = None
    ):
        """
        Initialize Embedding Manager.

        Args:
            model: Embedding model name
            dimensions: Optional output dimensions (for models that support it)
            api_key: OpenAI API key (defaults to env var)
        """
        self.model = model
        self.dimensions = dimensions
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError("OpenAI API key not provided and OPENAI_API_KEY env var not set")

        self.client = OpenAI(api_key=self.api_key)

        # Model metadata
        self.model_info = self._get_model_info()

    def _get_model_info(self) -> Dict[str, Any]:
        """Get information about the embedding model."""
        model_configs = {
            "text-embedding-3-small": {
                "default_dimensions": 1536,
                "max_dimensions": 1536,
                "cost_per_1m_tokens": 0.02
            },
            "text-embedding-3-large": {
                "default_dimensions": 3072,
                "max_dimensions": 3072,
                "cost_per_1m_tokens": 0.13
            },
            "text-embedding-ada-002": {
                "default_dimensions": 1536,
                "max_dimensions": 1536,
                "cost_per_1m_tokens": 0.10
            }
        }

        return model_configs.get(self.model, {
            "default_dimensions": 1536,
            "max_dimensions": 1536,
            "cost_per_1m_tokens": 0.10
        })

    def embed(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings for text.

        Args:
            text: Single text string or list of texts

        Returns:
            Embedding vector(s)
        """
        is_single = isinstance(text, str)
        texts = [text] if is_single else text

        # Remove empty strings
        texts = [t if t else " " for t in texts]

        # Call OpenAI API
        kwargs = {"input": texts, "model": self.model}
        if self.dimensions:
            kwargs["dimensions"] = self.dimensions

        response = self.client.embeddings.create(**kwargs)

        embeddings = [item.embedding for item in response.data]

        return embeddings[0] if is_single else embeddings

    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 100,
        show_progress: bool = False
    ) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of texts
            batch_size: Number of texts per API call
            show_progress: Show progress bar

        Returns:
            List of embedding vectors
        """
        all_embeddings = []

        if show_progress:
            from tqdm import tqdm
            batches = tqdm(range(0, len(texts), batch_size), desc="Embedding")
        else:
            batches = range(0, len(texts), batch_size)

        for i in batches:
            batch = texts[i:i + batch_size]
            embeddings = self.embed(batch)
            all_embeddings.extend(embeddings)

        return all_embeddings

    def cosine_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score
        """
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)

        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model."""
        return {
            "model": self.model,
            "dimensions": self.dimensions or self.model_info["default_dimensions"],
            "cost_per_1m_tokens": self.model_info["cost_per_1m_tokens"]
        }


class LocalEmbeddingManager:
    """
    Local embedding manager using sentence-transformers.
    Useful for cost-free experimentation.
    """

    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        """
        Initialize local embedding manager.

        Args:
            model: Sentence-transformers model name
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("sentence-transformers not installed. Install with: pip install sentence-transformers")

        self.model_name = model
        self.model = SentenceTransformer(model)
        self.dimensions = self.model.get_sentence_embedding_dimension()

    def embed(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Generate embeddings for text.

        Args:
            text: Single text string or list of texts

        Returns:
            Embedding vector(s)
        """
        is_single = isinstance(text, str)
        texts = [text] if is_single else text

        embeddings = self.model.encode(texts, show_progress_bar=False)
        embeddings = embeddings.tolist()

        return embeddings[0] if is_single else embeddings

    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False
    ) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar

        Returns:
            List of embedding vectors
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress
        )
        return embeddings.tolist()

    def cosine_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings."""
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)

        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model."""
        return {
            "model": self.model_name,
            "dimensions": self.dimensions,
            "cost_per_1m_tokens": 0.0,  # Local models are free
            "type": "local"
        }
