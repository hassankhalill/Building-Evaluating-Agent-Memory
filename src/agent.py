"""
Main Agent Class
Integrates STM, LTM, Entity Memory, and RAG for question answering
"""

import os
from typing import List, Dict, Any, Optional
from openai import OpenAI
from .memory import ShortTermMemory, LongTermMemory, EntityMemory
from .rag import Retriever


class MemoryAgent:
    """
    Stateful LLM agent with short-term, long-term, and entity memory.
    Uses RAG for retrieval-augmented generation.
    """

    def __init__(
        self,
        retriever: Retriever,
        stm: ShortTermMemory,
        ltm: Optional[LongTermMemory] = None,
        entity_memory: Optional[EntityMemory] = None,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        use_ltm: bool = True,
        use_entity_memory: bool = True
    ):
        """
        Initialize Memory Agent.

        Args:
            retriever: RAG retriever instance
            stm: Short-term memory instance
            ltm: Long-term memory instance
            entity_memory: Entity memory instance
            model: LLM model name
            api_key: OpenAI API key
            use_ltm: Whether to use long-term memory
            use_entity_memory: Whether to use entity memory
        """
        self.retriever = retriever
        self.stm = stm
        self.ltm = ltm
        self.entity_memory = entity_memory
        self.model = model
        self.use_ltm = use_ltm
        self.use_entity_memory = use_entity_memory

        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=self.api_key)

        # Session tracking
        self.session_id = None
        self.query_count = 0

    def answer(
        self,
        question: str,
        session_id: Optional[str] = None,
        retrieve_top_k: Optional[int] = None,
        return_context: bool = False
    ) -> Dict[str, Any]:
        """
        Answer a question using all memory components and RAG.

        Args:
            question: User question
            session_id: Optional session ID for tracking
            retrieve_top_k: Number of documents to retrieve
            return_context: Whether to return retrieved context

        Returns:
            Dictionary with answer and metadata
        """
        if session_id:
            self.session_id = session_id

        self.query_count += 1

        # Step 1: Retrieve relevant context from RAG
        retrieved_docs = self.retriever.retrieve(question, top_k=retrieve_top_k)
        rag_context = "\n\n".join([doc["text"] for doc in retrieved_docs])

        # Step 2: Get relevant information from LTM
        ltm_context = ""
        if self.use_ltm and self.ltm:
            ltm_facts = self.ltm.retrieve_facts(query=question, limit=3)
            if ltm_facts:
                ltm_parts = [f"- {fact['content']}" for fact in ltm_facts]
                ltm_context = "\n".join(ltm_parts)

        # Step 3: Get entity context
        entity_context = ""
        if self.use_entity_memory and self.entity_memory:
            # Simple entity extraction (in production, use NER)
            words = question.split()
            for word in words:
                entities = self.entity_memory.search_entities(word, limit=2)
                if entities:
                    entity_context += self.entity_memory.get_entity_context(entities[0]["entity_id"]) + "\n"

        # Step 4: Build the prompt with all context
        system_prompt = self._build_system_prompt(rag_context, ltm_context, entity_context)

        # Step 5: Get conversation history from STM
        stm_messages = self.stm.get_context()

        # Step 6: Call LLM
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(stm_messages)
        messages.append({"role": "user", "content": question})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7
        )

        answer = response.choices[0].message.content

        # Step 7: Update STM
        self.stm.add_message("user", question)
        self.stm.add_message("assistant", answer)

        # Step 8: Extract and save important information to LTM
        if self.use_ltm and self.ltm:
            # Save successful interaction
            self.ltm.save_task_outcome(
                task_description=f"Question: {question[:100]}",
                outcome=f"Answer: {answer[:200]}",
                success=True,
                metadata={"query_count": self.query_count, "session_id": self.session_id}
            )

            # Save high-salience facts (simple heuristic: if answer contains specific info)
            if len(answer) > 50 and not answer.startswith("I don't know"):
                self.ltm.save_fact(
                    content=f"Q: {question} A: {answer}",
                    salience_score=0.8,
                    context=f"Session {self.session_id}"
                )

        # Step 9: Update entity memory (extract entities from answer)
        if self.use_entity_memory and self.entity_memory:
            self._update_entities_from_text(answer)

        # Step 10: Prepare response
        result = {
            "answer": answer,
            "question": question,
            "retrieved_docs_count": len(retrieved_docs),
            "tokens_used": {
                "prompt": response.usage.prompt_tokens,
                "completion": response.usage.completion_tokens,
                "total": response.usage.total_tokens
            }
        }

        if return_context:
            result["context"] = {
                "rag": rag_context,
                "ltm": ltm_context,
                "entity": entity_context,
                "retrieved_docs": retrieved_docs
            }

        return result

    def _build_system_prompt(
        self,
        rag_context: str,
        ltm_context: str,
        entity_context: str
    ) -> str:
        """Build system prompt with all context."""
        prompt_parts = [
            "You are a helpful AI assistant with access to a knowledge base and memory systems.",
            "Use the following information to answer questions accurately and concisely."
        ]

        if rag_context:
            prompt_parts.append(f"\n## Retrieved Knowledge:\n{rag_context}")

        if ltm_context:
            prompt_parts.append(f"\n## Long-term Memory:\n{ltm_context}")

        if entity_context:
            prompt_parts.append(f"\n## Relevant Entities:\n{entity_context}")

        prompt_parts.append("\nProvide clear, accurate answers based on the provided information.")

        return "\n".join(prompt_parts)

    def _update_entities_from_text(self, text: str) -> None:
        """
        Simple entity extraction and update.
        In production, use a proper NER model.
        """
        # Simple heuristic: extract capitalized words as potential entities
        words = text.split()
        capitalized = [w.strip(".,!?;:") for w in words if w and w[0].isupper() and len(w) > 2]

        for word in capitalized[:5]:  # Limit to avoid noise
            # Check if it might be a person/organization/tool
            if word not in ["The", "A", "An", "I", "You", "It", "This", "That"]:
                self.entity_memory.add_entity(
                    entity_type="topic",
                    name=word,
                    attributes={"extracted_from": "answer"}
                )

    def clear_session(self) -> None:
        """Clear the current session (STM only)."""
        self.stm.clear()
        self.session_id = None
        self.query_count = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive agent statistics."""
        stats = {
            "session_id": self.session_id,
            "query_count": self.query_count,
            "stm": self.stm.get_stats(),
            "retriever": self.retriever.get_stats()
        }

        if self.ltm:
            stats["ltm"] = self.ltm.get_stats()

        if self.entity_memory:
            stats["entity_memory"] = self.entity_memory.get_stats()

        return stats
