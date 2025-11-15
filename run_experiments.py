"""
Main Experiment Runner
Runs all ablation studies (A-D) and generates results
"""

import os
import yaml
import argparse
from pathlib import Path
from dotenv import load_dotenv

from src.memory import ShortTermMemory, LongTermMemory, EntityMemory
from src.rag import FixedChunker, RecursiveChunker, EmbeddingManager, VectorStoreManager, Retriever
from src.agent import MemoryAgent
from src.ingestion import DocumentIngestionPipeline, load_sample_corpus
from src.evaluation import Evaluator, AblationExperiment, load_question_set


def setup_environment():
    """Load environment variables."""
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not found in environment")
        print("Please set it in .env file or as an environment variable")
        return False

    return True


def ingest_corpus(config, chunker, embedding_manager, vector_store):
    """Ingest the document corpus."""
    print("\n=== Ingesting Corpus ===")

    # Load sample corpus
    corpus = load_sample_corpus()
    print(f"Loaded {len(corpus)} documents")

    # Create ingestion pipeline
    pipeline = DocumentIngestionPipeline(
        chunker=chunker,
        embedding_manager=embedding_manager,
        vector_store=vector_store
    )

    # Ingest documents
    stats = pipeline.ingest_documents(corpus, show_progress=True)
    print(f"Ingested {stats['total_documents']} documents into {stats['total_chunks']} chunks")
    print(f"Average chunks per document: {stats['avg_chunks_per_doc']:.2f}")

    return stats


def create_agent_components(config, chunking_strategy="fixed", chunk_size=256, embedding_model="text-embedding-3-small", use_ltm=True):
    """Create agent components based on configuration."""

    # Create chunker
    if chunking_strategy == "fixed":
        chunker = FixedChunker(
            chunk_size=chunk_size,
            chunk_overlap=config['rag']['chunking']['fixed']['chunk_overlap']
        )
    else:  # recursive
        chunker = RecursiveChunker(
            chunk_size=chunk_size,
            chunk_overlap=config['rag']['chunking']['recursive']['chunk_overlap'],
            separators=config['rag']['chunking']['recursive']['separators']
        )

    # Create embedding manager
    embedding_config = config['rag']['embeddings']['config_1' if 'small' in embedding_model else 'config_2']
    embedding_manager = EmbeddingManager(
        model=embedding_config['model'],
        dimensions=embedding_config.get('dimensions')
    )

    # Create vector store (unique name for each configuration)
    collection_name = f"docs_{chunking_strategy}_{chunk_size}_{embedding_model.replace('-', '_')}"
    vector_store = VectorStoreManager(
        collection_name=collection_name,
        persist_directory=config['rag']['persist_directory']
    )

    # Check if we need to ingest
    if vector_store.count() == 0:
        print(f"Vector store empty, ingesting corpus with {chunking_strategy} chunking, size {chunk_size}")
        ingest_corpus(config, chunker, embedding_manager, vector_store)

    # Create retriever
    retriever = Retriever(
        vector_store=vector_store,
        embedding_manager=embedding_manager,
        top_k=config['rag']['retrieval']['top_k'],
        similarity_threshold=config['rag']['retrieval']['similarity_threshold']
    )

    # Create memory components
    stm = ShortTermMemory(
        max_tokens=config['stm']['max_tokens'],
        strategy=config['stm']['type'],
        window_size=config['stm']['window_size']
    )

    ltm = None
    if use_ltm:
        # Create unique LTM database for each config
        ltm_path = f"data/ltm_{chunking_strategy}_{chunk_size}.db"
        ltm = LongTermMemory(
            db_path=ltm_path,
            salience_threshold=config['ltm']['write_policy']['salience_threshold'],
            save_successful_outcomes=config['ltm']['write_policy']['save_successful_outcomes']
        )

    entity_memory = EntityMemory(
        storage_path=config['entity_memory']['storage_path'],
        track_types=config['entity_memory']['track_types']
    )

    # Create agent
    agent = MemoryAgent(
        retriever=retriever,
        stm=stm,
        ltm=ltm,
        entity_memory=entity_memory,
        use_ltm=use_ltm,
        use_entity_memory=config['entity_memory']['enabled']
    )

    return agent, chunker, embedding_manager


def run_ablation_a(config, evaluator, questions):
    """Ablation A: Chunk Size Comparison (256 vs 1024)"""
    print("\n" + "="*60)
    print("ABLATION A: Chunk Size (256 vs 1024)")
    print("="*60)
    print("This will test 2 configurations × 20 questions = 40 API calls")
    print("Estimated time: 2-4 minutes")
    print("="*60)

    results = []

    for i, chunk_size in enumerate([256, 1024], 1):
        print(f"\n[{i}/2] Testing chunk size: {chunk_size}")

        agent, _, _ = create_agent_components(
            config,
            chunking_strategy="fixed",
            chunk_size=chunk_size,
            embedding_model="text-embedding-3-small"
        )

        experiment = AblationExperiment(questions, evaluator, results_dir="results/ablation_a")
        result = experiment.run_experiment(
            agent,
            config_name=f"chunk_size_{chunk_size}",
            config_params={
                "chunk_size": chunk_size,
                "chunking_strategy": "fixed",
                "embedding_model": "text-embedding-3-small"
            }
        )

        results.append(result)

        # Print summary
        metrics = result["aggregate_metrics"]
        print(f"Hit Rate@5: {metrics['hit_rate@k_mean']:.3f}")
        print(f"MRR: {metrics['mrr_mean']:.3f}")
        print(f"Semantic Similarity: {metrics['semantic_similarity_mean']:.3f}")
        print(f"Latency P50: {metrics['p50']:.3f}s")
        print(f"Cost: ${metrics['total_cost_usd']:.4f}")

    # Compare results
    experiment.compare_experiments(results, "ablation_a_comparison.json")

    return results


def run_ablation_b(config, evaluator, questions):
    """Ablation B: Chunking Strategy (Fixed vs Recursive)"""
    print("\n" + "="*60)
    print("ABLATION B: Chunking Strategy (Fixed vs Recursive)")
    print("="*60)
    print("This will test 2 configurations × 20 questions = 40 API calls")
    print("Estimated time: 2-4 minutes")
    print("="*60)

    results = []

    for i, strategy in enumerate(["fixed", "recursive"], 1):
        print(f"\n[{i}/2] Testing strategy: {strategy}")

        agent, _, _ = create_agent_components(
            config,
            chunking_strategy=strategy,
            chunk_size=512,  # Use medium size for fair comparison
            embedding_model="text-embedding-3-small"
        )

        experiment = AblationExperiment(questions, evaluator, results_dir="results/ablation_b")
        result = experiment.run_experiment(
            agent,
            config_name=f"strategy_{strategy}",
            config_params={
                "chunk_size": 512,
                "chunking_strategy": strategy,
                "embedding_model": "text-embedding-3-small"
            }
        )

        results.append(result)

        metrics = result["aggregate_metrics"]
        print(f"Hit Rate@5: {metrics['hit_rate@k_mean']:.3f}")
        print(f"MRR: {metrics['mrr_mean']:.3f}")
        print(f"Semantic Similarity: {metrics['semantic_similarity_mean']:.3f}")
        print(f"Latency P50: {metrics['p50']:.3f}s")

    experiment.compare_experiments(results, "ablation_b_comparison.json")

    return results


def run_ablation_c(config, evaluator, questions):
    """Ablation C: Embeddings (Small vs Large)"""
    print("\n" + "="*60)
    print("ABLATION C: Embedding Models (Small vs Large)")
    print("="*60)
    print("This will test 2 configurations × 20 questions = 40 API calls")
    print("Estimated time: 2-4 minutes")
    print("="*60)

    results = []

    for i, model_type in enumerate(["text-embedding-3-small", "text-embedding-3-large"], 1):
        print(f"\n[{i}/2] Testing embedding: {model_type}")

        agent, _, _ = create_agent_components(
            config,
            chunking_strategy="recursive",
            chunk_size=512,
            embedding_model=model_type
        )

        experiment = AblationExperiment(questions, evaluator, results_dir="results/ablation_c")
        result = experiment.run_experiment(
            agent,
            config_name=f"embedding_{model_type.replace('-', '_')}",
            config_params={
                "chunk_size": 512,
                "chunking_strategy": "recursive",
                "embedding_model": model_type
            }
        )

        results.append(result)

        metrics = result["aggregate_metrics"]
        print(f"Hit Rate@5: {metrics['hit_rate@k_mean']:.3f}")
        print(f"MRR: {metrics['mrr_mean']:.3f}")
        print(f"Semantic Similarity: {metrics['semantic_similarity_mean']:.3f}")
        print(f"Cost: ${metrics['total_cost_usd']:.4f}")

    experiment.compare_experiments(results, "ablation_c_comparison.json")

    return results


def run_ablation_d(config, evaluator, questions):
    """Ablation D: Memory Policy (STM-only vs STM+LTM)"""
    print("\n" + "="*60)
    print("ABLATION D: Memory Policy (STM-only vs STM+LTM)")
    print("="*60)
    print("This will test 2 configurations × 20 questions = 40 API calls")
    print("Estimated time: 2-4 minutes")
    print("="*60)

    results = []

    for i, use_ltm in enumerate([False, True], 1):
        ltm_status = "stm_ltm" if use_ltm else "stm_only"
        print(f"\n[{i}/2] Testing memory policy: {ltm_status}")

        agent, _, _ = create_agent_components(
            config,
            chunking_strategy="recursive",
            chunk_size=512,
            embedding_model="text-embedding-3-small",
            use_ltm=use_ltm
        )

        experiment = AblationExperiment(questions, evaluator, results_dir="results/ablation_d")
        result = experiment.run_experiment(
            agent,
            config_name=f"memory_{ltm_status}",
            config_params={
                "chunk_size": 512,
                "chunking_strategy": "recursive",
                "embedding_model": "text-embedding-3-small",
                "use_ltm": use_ltm
            }
        )

        results.append(result)

        metrics = result["aggregate_metrics"]
        print(f"Hit Rate@5: {metrics['hit_rate@k_mean']:.3f}")
        print(f"MRR: {metrics['mrr_mean']:.3f}")
        print(f"Semantic Similarity: {metrics['semantic_similarity_mean']:.3f}")
        print(f"Latency P50: {metrics['p50']:.3f}s")

    experiment.compare_experiments(results, "ablation_d_comparison.json")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run Agent Memory Experiments")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--ablation", choices=["a", "b", "c", "d", "all"], default="all",
                        help="Which ablation to run")
    parser.add_argument("--skip-ingestion", action="store_true",
                        help="Skip corpus ingestion if already done")

    args = parser.parse_args()

    # Setup
    if not setup_environment():
        return

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Create directories
    Path("data").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    # Load questions
    questions = load_question_set()
    print(f"Loaded {len(questions)} evaluation questions")

    # Create evaluator
    evaluator = Evaluator(
        semantic_similarity_model=config['evaluation']['semantic_similarity_model']
    )

    # Print overall progress information
    print("\n" + "="*60)
    print("EXPERIMENT OVERVIEW")
    print("="*60)

    ablations_to_run = []
    if args.ablation in ["a", "all"]:
        ablations_to_run.append("A: Chunk Size")
    if args.ablation in ["b", "all"]:
        ablations_to_run.append("B: Chunking Strategy")
    if args.ablation in ["c", "all"]:
        ablations_to_run.append("C: Embedding Models")
    if args.ablation in ["d", "all"]:
        ablations_to_run.append("D: Memory Policy")

    print(f"Ablations to run: {len(ablations_to_run)}")
    for abl in ablations_to_run:
        print(f"  - {abl}")

    total_configs = len(ablations_to_run) * 2
    total_api_calls = total_configs * len(questions)

    print(f"\nTotal configurations: {total_configs}")
    print(f"Questions per config: {len(questions)}")
    print(f"Total API calls: {total_api_calls}")
    print(f"Estimated time: {total_configs * 2}-{total_configs * 4} minutes")
    print(f"Estimated cost: ${total_api_calls * 0.005:.2f} - ${total_api_calls * 0.015:.2f}")
    print("="*60)

    import time
    start_time = time.time()

    # Run ablations
    all_results = {}

    if args.ablation in ["a", "all"]:
        all_results["ablation_a"] = run_ablation_a(config, evaluator, questions)

    if args.ablation in ["b", "all"]:
        all_results["ablation_b"] = run_ablation_b(config, evaluator, questions)

    if args.ablation in ["c", "all"]:
        all_results["ablation_c"] = run_ablation_c(config, evaluator, questions)

    if args.ablation in ["d", "all"]:
        all_results["ablation_d"] = run_ablation_d(config, evaluator, questions)

    elapsed_time = time.time() - start_time

    print("\n" + "="*60)
    print("EXPERIMENTS COMPLETE!")
    print("="*60)
    print(f"Total time: {elapsed_time / 60:.1f} minutes")
    print(f"Completed {len(all_results)} ablation studies")
    print("\nResults saved to 'results/' directory")
    print("Run 'python visualize_results.py' to generate plots and analysis")


if __name__ == "__main__":
    main()
