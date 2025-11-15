"""
Demo Script - Quick demonstration of the Agent Memory System
Run this to see the agent in action before running full experiments
"""

import os
from dotenv import load_dotenv

from src.memory import ShortTermMemory, LongTermMemory, EntityMemory
from src.rag import FixedChunker, EmbeddingManager, VectorStoreManager, Retriever
from src.agent import MemoryAgent
from src.ingestion import DocumentIngestionPipeline, load_sample_corpus


def demo():
    """Run a quick demonstration of the agent."""

    print("="*60)
    print("Agent Memory System - Demo")
    print("="*60)

    # Load environment
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        print("\nError: OPENAI_API_KEY not found!")
        print("Please set it in .env file or as environment variable")
        return

    print("\n1. Setting up components...")

    # Create chunker
    chunker = FixedChunker(chunk_size=256, chunk_overlap=50)
    print("   [OK] Chunker created (fixed, 256 tokens)")

    # Create embedding manager
    embedding_manager = EmbeddingManager(model="text-embedding-3-small")
    print("   [OK] Embedding manager created (text-embedding-3-small)")

    # Create vector store
    vector_store = VectorStoreManager(
        collection_name="demo_collection",
        persist_directory="data/demo_vector_store"
    )
    print(f"   [OK] Vector store created (ChromaDB)")

    # Check if we need to ingest
    if vector_store.count() == 0:
        print("\n2. Ingesting sample corpus...")
        corpus = load_sample_corpus()
        print(f"   Loaded {len(corpus)} documents")

        pipeline = DocumentIngestionPipeline(chunker, embedding_manager, vector_store)
        stats = pipeline.ingest_documents(corpus, show_progress=True)

        print(f"   [OK] Ingested {stats['total_documents']} documents")
        print(f"   [OK] Created {stats['total_chunks']} chunks")
    else:
        print(f"\n2. Using existing vector store ({vector_store.count()} documents)")

    # Create memory components
    print("\n3. Creating memory systems...")
    stm = ShortTermMemory(max_tokens=2000, strategy="rolling_buffer")
    print("   [OK] Short-term memory (rolling buffer, 2000 tokens)")

    ltm = LongTermMemory(db_path="data/demo_ltm.db")
    print("   [OK] Long-term memory (SQLite)")

    entity_memory = EntityMemory(storage_path="data/demo_entities.json")
    print("   [OK] Entity memory")

    # Create retriever
    retriever = Retriever(
        vector_store=vector_store,
        embedding_manager=embedding_manager,
        top_k=3
    )
    print("   [OK] Retriever (top-3)")

    # Create agent
    agent = MemoryAgent(
        retriever=retriever,
        stm=stm,
        ltm=ltm,
        entity_memory=entity_memory,
        use_ltm=True,
        use_entity_memory=True
    )
    print("   [OK] Agent created with all memory systems")

    # Demo questions
    print("\n4. Asking questions...")
    print("="*60)

    questions = [
        "What is machine learning?",
        "What are neural networks?",
        "Can you explain the difference between supervised and unsupervised learning?"
    ]

    for i, question in enumerate(questions, 1):
        print(f"\n[Question {i}]: {question}")
        print("-" * 60)

        response = agent.answer(question, session_id="demo_session", return_context=True)

        print(f"[Answer]: {response['answer']}\n")
        print(f"[Stats]:")
        print(f"  - Retrieved {response['retrieved_docs_count']} documents")
        print(f"  - Tokens used: {response['tokens_used']['total']}")
        print(f"    (prompt: {response['tokens_used']['prompt']}, completion: {response['tokens_used']['completion']})")

        # Show retrieved sources
        if response['context']['retrieved_docs']:
            print(f"\n[Sources]:")
            for doc in response['context']['retrieved_docs'][:2]:
                source = doc['metadata'].get('source', 'Unknown')
                score = doc['score']
                print(f"  - {source} (score: {score:.3f})")

        print("="*60)

    # Show agent statistics
    print("\n5. Agent Statistics:")
    stats = agent.get_stats()
    print(f"   Session ID: {stats['session_id']}")
    print(f"   Query count: {stats['query_count']}")
    print(f"\n   STM:")
    print(f"     - Messages: {stats['stm']['message_count']}")
    print(f"     - Tokens: {stats['stm']['total_tokens']}/{stats['stm']['max_tokens']}")
    print(f"\n   LTM:")
    print(f"     - Facts: {stats['ltm']['fact_count']}")
    print(f"     - Task outcomes: {stats['ltm']['outcome_count']}")
    print(f"\n   Entity Memory:")
    print(f"     - Total entities: {stats['entity_memory']['total_entities']}")
    print(f"     - By type: {stats['entity_memory']['entities_by_type']}")

    print("\n" + "="*60)
    print("Demo complete!")
    print("="*60)
    print("\nNext steps:")
    print("  - Run full experiments: python run_experiments.py")
    print("  - Generate visualizations: python visualize_results.py")
    print("  - Explore the code in src/")


if __name__ == "__main__":
    demo()
