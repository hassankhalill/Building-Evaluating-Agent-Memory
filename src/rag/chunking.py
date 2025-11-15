"""
Text Chunking Strategies
Implements fixed-size and recursive chunking
"""

import tiktoken
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod


class BaseChunker(ABC):
    """Base class for text chunking strategies."""

    def __init__(self, chunk_size: int, chunk_overlap: int, model: str = "gpt-4o-mini"):
        """
        Initialize chunker.

        Args:
            chunk_size: Maximum tokens per chunk
            chunk_overlap: Number of overlapping tokens between chunks
            model: Model name for token counting
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = model

        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            self.encoding = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encoding.encode(text))

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Chunk text into smaller pieces.

        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to chunks

        Returns:
            List of chunk dictionaries with text and metadata
        """
        pass


class FixedChunker(BaseChunker):
    """
    Fixed-size chunking strategy.
    Splits text into chunks of fixed token size with overlap.
    """

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Chunk text using fixed-size strategy.

        Args:
            text: Text to chunk
            metadata: Optional metadata

        Returns:
            List of chunks
        """
        if metadata is None:
            metadata = {}

        # Encode text to tokens
        tokens = self.encoding.encode(text)
        chunks = []

        start = 0
        chunk_id = 0

        while start < len(tokens):
            # Get chunk tokens
            end = start + self.chunk_size
            chunk_tokens = tokens[start:end]

            # Decode back to text
            chunk_text = self.encoding.decode(chunk_tokens)

            # Create chunk dict
            chunk_dict = {
                "text": chunk_text,
                "chunk_id": chunk_id,
                "token_count": len(chunk_tokens),
                "metadata": {
                    **metadata,
                    "chunking_strategy": "fixed",
                    "chunk_size": self.chunk_size,
                    "overlap": self.chunk_overlap,
                    "position": start
                }
            }

            chunks.append(chunk_dict)

            # Move to next chunk with overlap
            start = start + self.chunk_size - self.chunk_overlap
            chunk_id += 1

        return chunks


class RecursiveChunker(BaseChunker):
    """
    Recursive chunking strategy.
    Attempts to split on semantic boundaries (paragraphs, sentences, etc.)
    """

    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        separators: Optional[List[str]] = None,
        model: str = "gpt-4o-mini"
    ):
        """
        Initialize recursive chunker.

        Args:
            chunk_size: Maximum tokens per chunk
            chunk_overlap: Number of overlapping tokens
            separators: List of separators to try (in order)
            model: Model for token counting
        """
        super().__init__(chunk_size, chunk_overlap, model)
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Chunk text using recursive strategy.

        Args:
            text: Text to chunk
            metadata: Optional metadata

        Returns:
            List of chunks
        """
        if metadata is None:
            metadata = {}

        chunks = []
        chunk_id = 0

        # Split recursively
        splits = self._recursive_split(text, self.separators)

        # Combine splits into chunks respecting size limits
        current_chunk = []
        current_tokens = 0

        for split in splits:
            split_tokens = self.count_tokens(split)

            if current_tokens + split_tokens <= self.chunk_size:
                current_chunk.append(split)
                current_tokens += split_tokens
            else:
                # Save current chunk
                if current_chunk:
                    chunk_text = " ".join(current_chunk)
                    chunks.append({
                        "text": chunk_text,
                        "chunk_id": chunk_id,
                        "token_count": current_tokens,
                        "metadata": {
                            **metadata,
                            "chunking_strategy": "recursive",
                            "chunk_size": self.chunk_size,
                            "overlap": self.chunk_overlap
                        }
                    })
                    chunk_id += 1

                # Handle overlap
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = " ".join(current_chunk)
                    overlap_tokens = self.count_tokens(overlap_text)

                    # Keep last few items for overlap
                    overlap_chunk = []
                    overlap_token_count = 0
                    for item in reversed(current_chunk):
                        item_tokens = self.count_tokens(item)
                        if overlap_token_count + item_tokens <= self.chunk_overlap:
                            overlap_chunk.insert(0, item)
                            overlap_token_count += item_tokens
                        else:
                            break

                    current_chunk = overlap_chunk
                    current_tokens = overlap_token_count
                else:
                    current_chunk = []
                    current_tokens = 0

                # Add new split
                current_chunk.append(split)
                current_tokens += split_tokens

        # Add final chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            chunks.append({
                "text": chunk_text,
                "chunk_id": chunk_id,
                "token_count": current_tokens,
                "metadata": {
                    **metadata,
                    "chunking_strategy": "recursive",
                    "chunk_size": self.chunk_size,
                    "overlap": self.chunk_overlap
                }
            })

        return chunks

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """
        Recursively split text on separators.

        Args:
            text: Text to split
            separators: List of separators

        Returns:
            List of text segments
        """
        if not separators:
            return [text]

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            return list(text)

        splits = text.split(separator)

        # If we got useful splits, recurse on each
        if len(splits) > 1:
            result = []
            for split in splits:
                if split:  # Skip empty splits
                    # Check if this split is still too large
                    if self.count_tokens(split) > self.chunk_size:
                        # Recurse with next separator
                        result.extend(self._recursive_split(split, remaining_separators))
                    else:
                        result.append(split)
            return result
        else:
            # Try next separator
            return self._recursive_split(text, remaining_separators)


class StructureAwareChunker(BaseChunker):
    """
    Structure-aware chunking for documents with clear structure.
    Attempts to keep sections/paragraphs intact.
    """

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Chunk text while preserving structure.

        Args:
            text: Text to chunk
            metadata: Optional metadata

        Returns:
            List of chunks
        """
        if metadata is None:
            metadata = {}

        # Detect headings and sections
        lines = text.split("\n")
        sections = []
        current_section = []

        for line in lines:
            # Check if line is a heading (simple heuristic)
            if line.strip() and (
                line.startswith("#") or
                len(line) < 100 and line[0].isupper() and line.strip().endswith(":")
            ):
                # Save previous section
                if current_section:
                    sections.append("\n".join(current_section))
                current_section = [line]
            else:
                current_section.append(line)

        # Add last section
        if current_section:
            sections.append("\n".join(current_section))

        # Now chunk sections
        chunks = []
        chunk_id = 0

        for section in sections:
            section_tokens = self.count_tokens(section)

            if section_tokens <= self.chunk_size:
                # Section fits in one chunk
                chunks.append({
                    "text": section,
                    "chunk_id": chunk_id,
                    "token_count": section_tokens,
                    "metadata": {
                        **metadata,
                        "chunking_strategy": "structure_aware",
                        "chunk_size": self.chunk_size
                    }
                })
                chunk_id += 1
            else:
                # Section too large, use recursive chunking
                recursive_chunker = RecursiveChunker(
                    self.chunk_size,
                    self.chunk_overlap,
                    model=self.model
                )
                sub_chunks = recursive_chunker.chunk(section, metadata)
                for sub_chunk in sub_chunks:
                    sub_chunk["chunk_id"] = chunk_id
                    sub_chunk["metadata"]["chunking_strategy"] = "structure_aware"
                    chunks.append(sub_chunk)
                    chunk_id += 1

        return chunks
