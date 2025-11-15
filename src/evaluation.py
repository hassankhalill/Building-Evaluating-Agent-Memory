"""
Evaluation Framework
Implements metrics and ablation study experiments
"""

import time
import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer
from pathlib import Path


class Evaluator:
    """
    Evaluates agent performance with various metrics.
    """

    def __init__(
        self,
        semantic_similarity_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize Evaluator.

        Args:
            semantic_similarity_model: Model for computing semantic similarity
        """
        self.similarity_model = SentenceTransformer(semantic_similarity_model)

    def evaluate_retrieval_quality(
        self,
        retrieved_docs: List[Dict[str, Any]],
        gold_doc_ids: List[str],
        k: int = 5
    ) -> Dict[str, float]:
        """
        Evaluate retrieval quality with hit rate and MRR.

        Args:
            retrieved_docs: Retrieved documents with metadata
            gold_doc_ids: IDs of gold standard relevant documents
            k: Top-k for evaluation

        Returns:
            Dictionary of metrics
        """
        # Hit rate at k: Did any gold document appear in top-k?
        retrieved_ids = [doc.get("metadata", {}).get("source", "") for doc in retrieved_docs[:k]]
        hit = any(gold_id in retrieved_ids for gold_id in gold_doc_ids)
        hit_rate = 1.0 if hit else 0.0

        # Mean Reciprocal Rank (MRR)
        mrr = 0.0
        for i, doc in enumerate(retrieved_docs[:k], 1):
            doc_id = doc.get("metadata", {}).get("source", "")
            if doc_id in gold_doc_ids:
                mrr = 1.0 / i
                break

        return {
            "hit_rate@k": hit_rate,
            "mrr": mrr,
            "k": k
        }

    def evaluate_answer_quality(
        self,
        generated_answer: str,
        reference_answer: str
    ) -> Dict[str, float]:
        """
        Evaluate answer quality using semantic similarity.

        Args:
            generated_answer: Generated answer from agent
            reference_answer: Reference (gold) answer

        Returns:
            Dictionary of metrics
        """
        # Compute embeddings
        gen_embedding = self.similarity_model.encode(generated_answer)
        ref_embedding = self.similarity_model.encode(reference_answer)

        # Cosine similarity
        similarity = np.dot(gen_embedding, ref_embedding) / (
            np.linalg.norm(gen_embedding) * np.linalg.norm(ref_embedding)
        )

        return {
            "semantic_similarity": float(similarity)
        }

    def evaluate_latency(
        self,
        latencies: List[float]
    ) -> Dict[str, float]:
        """
        Compute latency statistics.

        Args:
            latencies: List of latency measurements in seconds

        Returns:
            Dictionary of latency metrics
        """
        if not latencies:
            return {"p50": 0.0, "p95": 0.0, "mean": 0.0}

        sorted_latencies = sorted(latencies)
        p50_idx = int(len(sorted_latencies) * 0.5)
        p95_idx = int(len(sorted_latencies) * 0.95)

        return {
            "p50": sorted_latencies[p50_idx],
            "p95": sorted_latencies[p95_idx],
            "mean": np.mean(latencies),
            "std": np.std(latencies)
        }

    def estimate_cost(
        self,
        total_prompt_tokens: int,
        total_completion_tokens: int,
        embedding_tokens: int = 0,
        model: str = "gpt-4o-mini"
    ) -> Dict[str, float]:
        """
        Estimate API costs.

        Args:
            total_prompt_tokens: Total prompt tokens
            total_completion_tokens: Total completion tokens
            embedding_tokens: Total embedding tokens
            model: Model name

        Returns:
            Cost estimates
        """
        # Pricing (as of 2024)
        pricing = {
            "gpt-4o-mini": {
                "prompt": 0.150 / 1_000_000,  # per token
                "completion": 0.600 / 1_000_000
            },
            "gpt-4o": {
                "prompt": 5.00 / 1_000_000,
                "completion": 15.00 / 1_000_000
            },
            "text-embedding-3-small": 0.02 / 1_000_000,
            "text-embedding-3-large": 0.13 / 1_000_000
        }

        model_pricing = pricing.get(model, pricing["gpt-4o-mini"])

        llm_cost = (
            total_prompt_tokens * model_pricing["prompt"] +
            total_completion_tokens * model_pricing["completion"]
        )

        embedding_cost = embedding_tokens * pricing["text-embedding-3-small"]

        return {
            "llm_cost_usd": llm_cost,
            "embedding_cost_usd": embedding_cost,
            "total_cost_usd": llm_cost + embedding_cost,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "embedding_tokens": embedding_tokens
        }


class AblationExperiment:
    """
    Runs ablation studies to compare different configurations.
    """

    def __init__(
        self,
        questions: List[Dict[str, Any]],
        evaluator: Evaluator,
        results_dir: str = "results"
    ):
        """
        Initialize ablation experiment.

        Args:
            questions: List of question dicts with 'question', 'gold_answer', 'gold_doc_ids'
            evaluator: Evaluator instance
            results_dir: Directory to save results
        """
        self.questions = questions
        self.evaluator = evaluator
        self.results_dir = results_dir

        Path(results_dir).mkdir(parents=True, exist_ok=True)

    def run_experiment(
        self,
        agent,
        config_name: str,
        config_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Run a single experiment configuration.

        Args:
            agent: Agent instance
            config_name: Name of configuration
            config_params: Configuration parameters

        Returns:
            Experiment results
        """
        results = {
            "config_name": config_name,
            "config_params": config_params,
            "question_results": [],
            "aggregate_metrics": {}
        }

        latencies = []
        hit_rates = []
        mrrs = []
        similarities = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        from tqdm import tqdm

        print(f"Running experiment: {config_name}")
        print(f"Total questions: {len(self.questions)}")
        print(f"Estimated time: {len(self.questions) * 3:.0f}-{len(self.questions) * 5:.0f} seconds")
        print()

        for i, q_data in enumerate(tqdm(self.questions, desc=f"Processing {config_name}", unit="question")):
            question = q_data["question"]
            gold_answer = q_data["gold_answer"]
            gold_doc_ids = q_data.get("gold_doc_ids", [])

            # Measure latency
            start_time = time.time()

            try:
                # Get answer from agent
                response = agent.answer(
                    question,
                    return_context=True
                )

                latency = time.time() - start_time

                # Evaluate retrieval quality
                retrieval_metrics = self.evaluator.evaluate_retrieval_quality(
                    response["context"]["retrieved_docs"],
                    gold_doc_ids,
                    k=5
                )

                # Evaluate answer quality
                answer_metrics = self.evaluator.evaluate_answer_quality(
                    response["answer"],
                    gold_answer
                )

                # Collect metrics
                hit_rates.append(retrieval_metrics["hit_rate@k"])
                mrrs.append(retrieval_metrics["mrr"])
                similarities.append(answer_metrics["semantic_similarity"])
                latencies.append(latency)

                total_prompt_tokens += response["tokens_used"]["prompt"]
                total_completion_tokens += response["tokens_used"]["completion"]

                # Store question result
                results["question_results"].append({
                    "question": question,
                    "generated_answer": response["answer"],
                    "gold_answer": gold_answer,
                    "retrieval_metrics": retrieval_metrics,
                    "answer_metrics": answer_metrics,
                    "latency": latency,
                    "tokens_used": response["tokens_used"]
                })

            except Exception as e:
                print(f"Error processing question '{question}': {e}")
                results["question_results"].append({
                    "question": question,
                    "error": str(e)
                })

        # Compute aggregate metrics
        latency_metrics = self.evaluator.evaluate_latency(latencies)
        cost_metrics = self.evaluator.estimate_cost(
            total_prompt_tokens,
            total_completion_tokens,
            model=config_params.get("model", "gpt-4o-mini")
        )

        results["aggregate_metrics"] = {
            "hit_rate@k_mean": np.mean(hit_rates) if hit_rates else 0.0,
            "mrr_mean": np.mean(mrrs) if mrrs else 0.0,
            "semantic_similarity_mean": np.mean(similarities) if similarities else 0.0,
            "semantic_similarity_std": np.std(similarities) if similarities else 0.0,
            **latency_metrics,
            **cost_metrics
        }

        # Save results
        self._save_results(config_name, results)

        return results

    def _save_results(self, config_name: str, results: Dict[str, Any]) -> None:
        """Save experiment results to file."""
        filename = f"{self.results_dir}/{config_name}.json"

        # Make results JSON-serializable
        serializable_results = json.loads(json.dumps(results, default=str))

        with open(filename, "w") as f:
            json.dump(serializable_results, f, indent=2)

        print(f"Results saved to {filename}")

    def compare_experiments(
        self,
        results_list: List[Dict[str, Any]],
        output_file: str = "comparison.json"
    ) -> Dict[str, Any]:
        """
        Compare multiple experiment results.

        Args:
            results_list: List of experiment results
            output_file: Output file name

        Returns:
            Comparison dictionary
        """
        comparison = {
            "experiments": [],
            "best_configs": {}
        }

        metrics_to_compare = [
            "hit_rate@k_mean",
            "mrr_mean",
            "semantic_similarity_mean",
            "p50",
            "p95",
            "total_cost_usd"
        ]

        # Collect metrics from each experiment
        for result in results_list:
            config_name = result["config_name"]
            metrics = result["aggregate_metrics"]

            comparison["experiments"].append({
                "config_name": config_name,
                "metrics": {k: metrics.get(k, 0.0) for k in metrics_to_compare}
            })

        # Find best configurations for each metric
        for metric in metrics_to_compare:
            # For cost and latency, lower is better
            reverse = metric not in ["total_cost_usd", "p50", "p95"]

            sorted_experiments = sorted(
                comparison["experiments"],
                key=lambda x: x["metrics"][metric],
                reverse=reverse
            )

            if sorted_experiments:
                comparison["best_configs"][metric] = {
                    "config_name": sorted_experiments[0]["config_name"],
                    "value": sorted_experiments[0]["metrics"][metric]
                }

        # Save comparison
        with open(f"{self.results_dir}/{output_file}", "w") as f:
            json.dump(comparison, f, indent=2)

        return comparison


def load_question_set() -> List[Dict[str, Any]]:
    """
    Load a comprehensive question set for evaluation.
    Each question includes the question, gold answer, and relevant document sources.
    """
    questions = [
        {
            "question": "What is machine learning?",
            "gold_answer": "Machine learning is a subset of AI that develops algorithms enabling computers to improve performance through experience, learning from data to identify patterns and make decisions with minimal human intervention.",
            "gold_doc_ids": ["intro_to_ml.txt"]
        },
        {
            "question": "What are the three main types of machine learning?",
            "gold_answer": "The three main types are supervised learning, unsupervised learning, and reinforcement learning.",
            "gold_doc_ids": ["intro_to_ml.txt"]
        },
        {
            "question": "How do neural networks work?",
            "gold_answer": "Neural networks are computing systems inspired by biological neural networks, consisting of layers of interconnected nodes that process information. Each connection has a weight that adjusts during learning.",
            "gold_doc_ids": ["neural_networks.txt"]
        },
        {
            "question": "What is Natural Language Processing used for?",
            "gold_answer": "NLP helps computers understand and manipulate human language. It's used for sentiment analysis, machine translation, named entity recognition, and question answering.",
            "gold_doc_ids": ["nlp_basics.txt"]
        },
        {
            "question": "Explain supervised learning",
            "gold_answer": "Supervised learning is a paradigm where algorithms learn from labeled training data to map inputs to outputs. Common tasks include classification and regression. Popular algorithms include linear regression, decision trees, and support vector machines.",
            "gold_doc_ids": ["supervised_learning.txt"]
        },
        {
            "question": "What is the difference between supervised and unsupervised learning?",
            "gold_answer": "Supervised learning uses labeled data to learn input-output mappings, while unsupervised learning finds hidden patterns in unlabeled data through tasks like clustering and dimensionality reduction.",
            "gold_doc_ids": ["supervised_learning.txt", "unsupervised_learning.txt"]
        },
        {
            "question": "What is reinforcement learning?",
            "gold_answer": "Reinforcement learning is where an agent learns to make decisions by performing actions in an environment to maximize cumulative reward, learning through trial and error with feedback in the form of rewards or penalties.",
            "gold_doc_ids": ["reinforcement_learning.txt"]
        },
        {
            "question": "What are CNNs and what are they used for?",
            "gold_answer": "Convolutional Neural Networks (CNNs) are specialized deep learning architectures for processing grid-like data, particularly images. They use convolutional layers to detect features and are used for image classification, object detection, and facial recognition.",
            "gold_doc_ids": ["cnn_architecture.txt"]
        },
        {
            "question": "What problem do LSTMs solve?",
            "gold_answer": "LSTMs (Long Short-Term Memory networks) solve the vanishing gradient problem in traditional RNNs, allowing networks to better handle long-term dependencies in sequential data.",
            "gold_doc_ids": ["rnn_lstm.txt"]
        },
        {
            "question": "What is transfer learning?",
            "gold_answer": "Transfer learning is a technique where a model trained on one task is repurposed for a related task, leveraging pre-existing knowledge. It's useful when you have limited data for the target task.",
            "gold_doc_ids": ["transfer_learning.txt"]
        },
        {
            "question": "Why is data preprocessing important?",
            "gold_answer": "Data preprocessing transforms raw data into a suitable format for modeling. It includes handling missing values, encoding categorical variables, scaling features, and removing outliers. Poor preprocessing can lead to biased or inaccurate models.",
            "gold_doc_ids": ["data_preprocessing.txt"]
        },
        {
            "question": "What metrics are used to evaluate classification models?",
            "gold_answer": "Common classification metrics include accuracy, precision, recall, F1-score, and ROC-AUC. These measure different aspects of model performance.",
            "gold_doc_ids": ["model_evaluation.txt"]
        },
        {
            "question": "What are transformers in deep learning?",
            "gold_answer": "Transformers are neural network architectures that use self-attention mechanisms to process sequences in parallel. They can capture long-range dependencies effectively and form the basis of models like BERT and GPT.",
            "gold_doc_ids": ["transformers.txt"]
        },
        {
            "question": "Explain the attention mechanism",
            "gold_answer": "Attention mechanisms allow neural networks to focus on specific parts of input when making predictions. Self-attention enables each position to attend to all positions, capturing various relationships in the data.",
            "gold_doc_ids": ["attention_mechanism.txt"]
        },
        {
            "question": "What is gradient descent?",
            "gold_answer": "Gradient descent is an optimization algorithm that minimizes loss functions by iteratively adjusting parameters in the direction of steepest descent. Variants include SGD, mini-batch gradient descent, and advanced optimizers like Adam.",
            "gold_doc_ids": ["optimization.txt"]
        },
        {
            "question": "How does regularization help machine learning models?",
            "gold_answer": "Regularization prevents overfitting by adding constraints or penalties to models. Techniques include L1/L2 regularization, dropout, and early stopping, helping models generalize better to new data.",
            "gold_doc_ids": ["regularization.txt"]
        },
        {
            "question": "What are ensemble methods?",
            "gold_answer": "Ensemble methods combine multiple models to create stronger predictors. Techniques include bagging (Random Forests), boosting (XGBoost), and stacking. They often achieve better performance than individual models.",
            "gold_doc_ids": ["ensemble_methods.txt"]
        },
        {
            "question": "What are GANs?",
            "gold_answer": "Generative Adversarial Networks consist of a generator that creates synthetic data and a discriminator that distinguishes real from fake. They train competitively and are used for image synthesis, style transfer, and data augmentation.",
            "gold_doc_ids": ["gans.txt"]
        },
        {
            "question": "What ethical concerns exist in AI?",
            "gold_answer": "Key ethical concerns include bias in training data leading to discrimination, privacy violations, lack of transparency in AI decisions, and employment impacts. Addressing these requires fairness metrics, differential privacy, and explainable AI techniques.",
            "gold_doc_ids": ["ai_ethics.txt"]
        },
        {
            "question": "What is hyperparameter tuning?",
            "gold_answer": "Hyperparameter tuning finds optimal hyperparameters set before training, such as learning rate and batch size. Methods include grid search, random search, and Bayesian optimization.",
            "gold_doc_ids": ["hyperparameter_tuning.txt"]
        }
    ]

    return questions
