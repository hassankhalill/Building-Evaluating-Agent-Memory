"""
Short-Term Memory (STM) Implementation
Maintains working memory within a session with token budgeting
"""

import tiktoken
from typing import List, Dict, Any, Optional
from collections import deque


class ShortTermMemory:
    """
    Manages short-term memory for an agent session.
    Supports rolling buffer and summarization strategies.
    """

    def __init__(
        self,
        max_tokens: int = 2000,
        strategy: str = "rolling_buffer",
        window_size: int = 10,
        model: str = "gpt-4o-mini"
    ):
        """
        Initialize Short-Term Memory.

        Args:
            max_tokens: Maximum number of tokens to maintain in STM
            strategy: 'rolling_buffer' or 'summarization'
            window_size: Number of recent messages to keep (rolling buffer)
            model: Model name for token counting
        """
        self.max_tokens = max_tokens
        self.strategy = strategy
        self.window_size = window_size
        self.model = model

        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            self.encoding = tiktoken.get_encoding("cl100k_base")

        self.messages: deque = deque(maxlen=window_size)
        self.summary: Optional[str] = None
        self.current_tokens = 0

    def add_message(self, role: str, content: str) -> None:
        """
        Add a message to short-term memory.

        Args:
            role: Message role (user, assistant, system)
            content: Message content
        """
        message = {"role": role, "content": content}
        token_count = self._count_tokens(content)

        if self.strategy == "rolling_buffer":
            self.messages.append(message)
            self._maintain_token_budget()
        elif self.strategy == "summarization":
            self.messages.append(message)
            if self._get_total_tokens() > self.max_tokens:
                self._summarize_old_messages()

    def get_context(self) -> List[Dict[str, str]]:
        """
        Get the current context from STM.

        Returns:
            List of messages within token budget
        """
        if self.strategy == "summarization" and self.summary:
            context = [{"role": "system", "content": f"Previous conversation summary: {self.summary}"}]
            context.extend(list(self.messages))
            return context
        else:
            return list(self.messages)

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encoding.encode(text))

    def _get_total_tokens(self) -> int:
        """Get total tokens in current messages."""
        total = 0
        for msg in self.messages:
            total += self._count_tokens(msg["content"])
        return total

    def _maintain_token_budget(self) -> None:
        """Remove oldest messages to stay within token budget."""
        while self._get_total_tokens() > self.max_tokens and len(self.messages) > 1:
            self.messages.popleft()

    def _summarize_old_messages(self) -> None:
        """
        Summarize older messages to compress memory.
        Note: In a real implementation, this would call an LLM.
        For this assignment, we'll use a simple truncation.
        """
        # Keep last few messages, summarize the rest
        if len(self.messages) > 5:
            old_messages = list(self.messages)[:len(self.messages) - 5]
            recent_messages = list(self.messages)[len(self.messages) - 5:]

            # Simple summary (in production, use LLM)
            summary_parts = []
            for msg in old_messages:
                summary_parts.append(f"{msg['role']}: {msg['content'][:100]}...")

            self.summary = " | ".join(summary_parts)
            self.messages.clear()
            self.messages.extend(recent_messages)

    def clear(self) -> None:
        """Clear all short-term memory."""
        self.messages.clear()
        self.summary = None
        self.current_tokens = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        return {
            "strategy": self.strategy,
            "message_count": len(self.messages),
            "total_tokens": self._get_total_tokens(),
            "max_tokens": self.max_tokens,
            "has_summary": self.summary is not None
        }
