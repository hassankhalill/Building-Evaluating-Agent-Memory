"""
Document Ingestion Pipeline
Handles loading, parsing, chunking, and indexing documents
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from .rag import FixedChunker, RecursiveChunker, EmbeddingManager, VectorStoreManager
import uuid


class DocumentIngestionPipeline:
    """
    Pipeline for ingesting documents into the RAG system.
    """

    def __init__(
        self,
        chunker,
        embedding_manager: EmbeddingManager,
        vector_store: VectorStoreManager
    ):
        """
        Initialize ingestion pipeline.

        Args:
            chunker: Chunking strategy instance
            embedding_manager: Embedding manager
            vector_store: Vector store
        """
        self.chunker = chunker
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def ingest_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        show_progress: bool = False
    ) -> int:
        """
        Ingest a single text document.

        Args:
            text: Document text
            metadata: Optional metadata
            show_progress: Show progress

        Returns:
            Number of chunks created
        """
        # Chunk the text
        chunks = self.chunker.chunk(text, metadata)

        # Extract text from chunks
        chunk_texts = [chunk["text"] for chunk in chunks]

        # Generate embeddings
        embeddings = self.embedding_manager.embed_batch(
            chunk_texts,
            show_progress=show_progress
        )

        # Generate IDs
        ids = [f"{metadata.get('source', 'doc')}_{uuid.uuid4().hex[:8]}_chunk_{i}"
               for i in range(len(chunks))]

        # Extract metadata
        metadatas = [chunk["metadata"] for chunk in chunks]

        # Add to vector store
        self.vector_store.add_documents(
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

        return len(chunks)

    def ingest_documents(
        self,
        documents: List[Dict[str, Any]],
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Ingest multiple documents.

        Args:
            documents: List of document dicts with 'text' and optional 'metadata'
            show_progress: Show progress

        Returns:
            Ingestion statistics
        """
        total_chunks = 0
        total_docs = len(documents)

        if show_progress:
            from tqdm import tqdm
            doc_iterator = tqdm(documents, desc="Ingesting documents")
        else:
            doc_iterator = documents

        for doc in doc_iterator:
            text = doc["text"]
            metadata = doc.get("metadata", {})

            chunks_count = self.ingest_text(text, metadata, show_progress=False)
            total_chunks += chunks_count

        return {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "avg_chunks_per_doc": total_chunks / total_docs if total_docs > 0 else 0
        }

    def ingest_from_directory(
        self,
        directory: str,
        file_extensions: Optional[List[str]] = None,
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Ingest all documents from a directory.

        Args:
            directory: Directory path
            file_extensions: List of file extensions to include
            show_progress: Show progress

        Returns:
            Ingestion statistics
        """
        if file_extensions is None:
            file_extensions = [".txt", ".md"]

        documents = []
        for file_path in Path(directory).rglob("*"):
            if file_path.suffix in file_extensions:
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()

                documents.append({
                    "text": text,
                    "metadata": {
                        "source": file_path.name,
                        "path": str(file_path),
                        "extension": file_path.suffix
                    }
                })

        return self.ingest_documents(documents, show_progress)


def load_sample_corpus() -> List[Dict[str, Any]]:
    """
    Load a sample corpus about AI and Machine Learning.
    Returns 20+ documents covering various topics.
    """
    corpus = [
        {
            "text": """Machine Learning is a subset of artificial intelligence that focuses on developing algorithms
            and statistical models that enable computers to improve their performance on tasks through experience.
            The core idea is that systems can learn from data, identify patterns, and make decisions with minimal
            human intervention. There are three main types of machine learning: supervised learning, unsupervised
            learning, and reinforcement learning. Each approach has its own strengths and is suited for different
            types of problems.""",
            "metadata": {"source": "intro_to_ml.txt", "topic": "machine_learning", "difficulty": "beginner"}
        },
        {
            "text": """Neural Networks are computing systems inspired by biological neural networks in animal brains.
            They consist of layers of interconnected nodes (neurons) that process information. Each connection
            has a weight that adjusts as learning proceeds. Deep learning uses neural networks with many layers
            (deep neural networks) to analyze various factors of data. Applications include image recognition,
            natural language processing, and game playing. The backpropagation algorithm is commonly used to
            train neural networks by adjusting weights based on the error of predictions.""",
            "metadata": {"source": "neural_networks.txt", "topic": "deep_learning", "difficulty": "intermediate"}
        },
        {
            "text": """Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret,
            and manipulate human language. NLP draws from many disciplines, including computer science and
            computational linguistics. Key challenges in NLP include sentiment analysis, machine translation,
            named entity recognition, and question answering. Modern NLP systems use transformer architectures
            like BERT and GPT, which have revolutionized the field with their ability to understand context.""",
            "metadata": {"source": "nlp_basics.txt", "topic": "nlp", "difficulty": "intermediate"}
        },
        {
            "text": """Supervised Learning is a machine learning paradigm where the algorithm learns from labeled training
            data. The goal is to learn a mapping from inputs to outputs based on example input-output pairs.
            Common supervised learning tasks include classification (predicting discrete labels) and regression
            (predicting continuous values). Popular algorithms include linear regression, logistic regression,
            decision trees, random forests, and support vector machines. The quality of supervised learning
            depends heavily on the quality and quantity of labeled training data.""",
            "metadata": {"source": "supervised_learning.txt", "topic": "machine_learning", "difficulty": "beginner"}
        },
        {
            "text": """Unsupervised Learning deals with finding hidden patterns in unlabeled data. Unlike supervised
            learning, there are no predefined labels or outcomes. Common unsupervised learning tasks include
            clustering (grouping similar data points), dimensionality reduction (reducing the number of features),
            and anomaly detection (finding unusual patterns). K-means, hierarchical clustering, and DBSCAN are
            popular clustering algorithms. Principal Component Analysis (PCA) and t-SNE are widely used for
            dimensionality reduction.""",
            "metadata": {"source": "unsupervised_learning.txt", "topic": "machine_learning", "difficulty": "intermediate"}
        },
        {
            "text": """Reinforcement Learning is a type of machine learning where an agent learns to make decisions
            by performing actions in an environment to maximize cumulative reward. The agent learns through
            trial and error, receiving feedback in the form of rewards or penalties. Key concepts include
            states, actions, rewards, and policies. Famous applications include AlphaGo, which defeated world
            champions in the game of Go, and autonomous driving systems. Q-learning and Deep Q-Networks (DQN)
            are popular reinforcement learning algorithms.""",
            "metadata": {"source": "reinforcement_learning.txt", "topic": "machine_learning", "difficulty": "advanced"}
        },
        {
            "text": """Convolutional Neural Networks (CNNs) are specialized deep learning architectures designed
            for processing grid-like data, particularly images. CNNs use convolutional layers that apply
            filters to detect features like edges, textures, and patterns. Pooling layers reduce spatial
            dimensions while preserving important information. CNNs have achieved breakthrough results in
            computer vision tasks including image classification, object detection, and facial recognition.
            Famous CNN architectures include LeNet, AlexNet, VGG, ResNet, and EfficientNet.""",
            "metadata": {"source": "cnn_architecture.txt", "topic": "deep_learning", "difficulty": "advanced"}
        },
        {
            "text": """Recurrent Neural Networks (RNNs) are designed to work with sequential data by maintaining
            an internal state (memory). Unlike feedforward networks, RNNs have connections that loop back,
            allowing information to persist. This makes them ideal for tasks involving sequences like time
            series prediction, speech recognition, and language modeling. However, traditional RNNs suffer
            from vanishing gradient problems. Long Short-Term Memory (LSTM) and Gated Recurrent Units (GRU)
            were developed to address these issues.""",
            "metadata": {"source": "rnn_lstm.txt", "topic": "deep_learning", "difficulty": "advanced"}
        },
        {
            "text": """Transfer Learning is a machine learning technique where a model trained on one task is
            repurposed for a related task. Instead of training from scratch, we leverage knowledge gained
            from solving one problem and apply it to a different but related problem. This is particularly
            useful when you have limited data for your target task. Pre-trained models like ImageNet for
            computer vision or BERT for NLP can be fine-tuned for specific applications, saving time and
            computational resources.""",
            "metadata": {"source": "transfer_learning.txt", "topic": "machine_learning", "difficulty": "intermediate"}
        },
        {
            "text": """Data Preprocessing is a crucial step in machine learning that involves transforming raw
            data into a format suitable for modeling. Common preprocessing steps include handling missing
            values, encoding categorical variables, scaling numerical features, and removing outliers.
            Feature engineering involves creating new features from existing ones to improve model performance.
            Data normalization and standardization ensure that features are on similar scales. Poor data
            preprocessing can lead to biased or inaccurate models, making this step critical for success.""",
            "metadata": {"source": "data_preprocessing.txt", "topic": "machine_learning", "difficulty": "beginner"}
        },
        {
            "text": """Model Evaluation is essential for assessing machine learning model performance. For
            classification tasks, common metrics include accuracy, precision, recall, F1-score, and ROC-AUC.
            For regression tasks, we use metrics like Mean Squared Error (MSE), Root Mean Squared Error (RMSE),
            and R-squared. Cross-validation techniques like k-fold cross-validation help ensure models
            generalize well to unseen data. It's important to avoid overfitting (model performs well on
            training data but poorly on test data) and underfitting (model is too simple to capture patterns).""",
            "metadata": {"source": "model_evaluation.txt", "topic": "machine_learning", "difficulty": "intermediate"}
        },
        {
            "text": """Transformers are a type of neural network architecture that has revolutionized NLP and
            other domains. Introduced in the paper 'Attention Is All You Need', transformers use self-attention
            mechanisms to process input sequences in parallel rather than sequentially. This allows them to
            capture long-range dependencies more effectively than RNNs. BERT, GPT, and T5 are all based on
            transformer architecture. Transformers have also been successfully applied to computer vision
            (Vision Transformers) and other domains.""",
            "metadata": {"source": "transformers.txt", "topic": "deep_learning", "difficulty": "advanced"}
        },
        {
            "text": """Attention Mechanisms allow neural networks to focus on specific parts of the input when
            making predictions. In sequence-to-sequence models, attention helps the decoder focus on relevant
            parts of the input sequence. Self-attention, used in transformers, allows each position in a
            sequence to attend to all positions. Multi-head attention uses multiple attention mechanisms in
            parallel, allowing the model to capture different types of relationships. Attention mechanisms
            have become fundamental to modern deep learning architectures.""",
            "metadata": {"source": "attention_mechanism.txt", "topic": "deep_learning", "difficulty": "advanced"}
        },
        {
            "text": """Gradient Descent is an optimization algorithm used to minimize the loss function in machine
            learning models. It works by iteratively adjusting model parameters in the direction of steepest
            descent of the loss function. Variants include Stochastic Gradient Descent (SGD), which updates
            parameters using one sample at a time, and Mini-batch Gradient Descent, which uses small batches.
            Advanced optimizers like Adam, RMSprop, and AdaGrad adapt learning rates during training to
            improve convergence speed and stability.""",
            "metadata": {"source": "optimization.txt", "topic": "machine_learning", "difficulty": "intermediate"}
        },
        {
            "text": """Regularization techniques prevent overfitting by adding constraints or penalties to the
            model. L1 regularization (Lasso) adds the absolute value of coefficients to the loss function,
            leading to sparse models. L2 regularization (Ridge) adds the square of coefficients, preventing
            any single feature from having too much influence. Dropout, commonly used in neural networks,
            randomly deactivates neurons during training. Early stopping halts training when validation
            performance stops improving. These techniques help models generalize better to new data.""",
            "metadata": {"source": "regularization.txt", "topic": "machine_learning", "difficulty": "intermediate"}
        },
        {
            "text": """Ensemble Methods combine multiple models to create a stronger predictor. Bagging
            (Bootstrap Aggregating) trains multiple models on different subsets of data and averages their
            predictions. Random Forests use bagging with decision trees. Boosting trains models sequentially,
            with each model trying to correct the errors of previous ones. XGBoost and LightGBM are popular
            boosting algorithms. Stacking combines predictions from multiple models using another model.
            Ensemble methods often achieve better performance than individual models.""",
            "metadata": {"source": "ensemble_methods.txt", "topic": "machine_learning", "difficulty": "advanced"}
        },
        {
            "text": """Generative Adversarial Networks (GANs) consist of two neural networks: a generator that
            creates synthetic data and a discriminator that tries to distinguish real from fake data. They
            train in a competitive process where the generator improves at creating realistic data while the
            discriminator gets better at detection. GANs have been used to generate realistic images, videos,
            and audio. Applications include image synthesis, style transfer, and data augmentation. Challenges
            include training instability and mode collapse.""",
            "metadata": {"source": "gans.txt", "topic": "deep_learning", "difficulty": "advanced"}
        },
        {
            "text": """Feature Selection is the process of selecting the most relevant features for model training.
            It reduces dimensionality, improves model performance, and decreases training time. Filter methods
            rank features based on statistical tests. Wrapper methods evaluate subsets of features using the
            model itself. Embedded methods perform feature selection during model training. Common techniques
            include correlation analysis, mutual information, recursive feature elimination, and L1
            regularization. Proper feature selection can significantly improve model accuracy and interpretability.""",
            "metadata": {"source": "feature_selection.txt", "topic": "machine_learning", "difficulty": "intermediate"}
        },
        {
            "text": """Computer Vision is a field of AI that enables computers to derive meaningful information
            from visual inputs like images and videos. Key tasks include image classification, object detection,
            image segmentation, and face recognition. Modern computer vision relies heavily on deep learning,
            particularly CNNs. Applications span autonomous vehicles, medical image analysis, surveillance,
            and augmented reality. Recent advances include Vision Transformers and multimodal models that
            combine vision and language understanding.""",
            "metadata": {"source": "computer_vision.txt", "topic": "computer_vision", "difficulty": "intermediate"}
        },
        {
            "text": """Ethics in AI addresses the moral implications of artificial intelligence systems. Key
            concerns include bias in training data leading to discriminatory outcomes, privacy violations
            from data collection, transparency and explainability of AI decisions, and the impact on employment.
            Fairness metrics help measure and mitigate bias. Differential privacy protects individual data.
            Explainable AI (XAI) techniques make model decisions interpretable. As AI systems become more
            prevalent, addressing these ethical considerations is crucial for responsible development.""",
            "metadata": {"source": "ai_ethics.txt", "topic": "ai_ethics", "difficulty": "intermediate"}
        },
        {
            "text": """Hyperparameter Tuning is the process of finding optimal hyperparameters for machine learning
            models. Unlike model parameters learned during training, hyperparameters are set before training
            begins. Examples include learning rate, batch size, number of layers, and regularization strength.
            Grid search exhaustively tries all combinations. Random search samples randomly. Bayesian
            optimization uses probabilistic models to guide the search. Automated hyperparameter tuning can
            significantly improve model performance but requires computational resources.""",
            "metadata": {"source": "hyperparameter_tuning.txt", "topic": "machine_learning", "difficulty": "intermediate"}
        },
        {
            "text": """Autoencoders are neural networks designed to learn efficient representations of data through
            unsupervised learning. They consist of an encoder that compresses input into a latent representation
            and a decoder that reconstructs the original input. Variational Autoencoders (VAEs) learn probabilistic
            latent representations and can generate new samples. Autoencoders are used for dimensionality
            reduction, anomaly detection, denoising, and data compression. They've been applied to images,
            text, and time series data.""",
            "metadata": {"source": "autoencoders.txt", "topic": "deep_learning", "difficulty": "advanced"}
        },
        {
            "text": """Edge AI refers to running artificial intelligence algorithms locally on hardware devices
            rather than in the cloud. This enables real-time processing, reduces latency, improves privacy,
            and works without internet connectivity. Challenges include limited computational power, memory
            constraints, and power consumption. Techniques like model compression, quantization, and pruning
            make models suitable for edge deployment. Applications include smartphones, IoT devices, autonomous
            vehicles, and industrial sensors. Edge AI is becoming increasingly important for privacy-sensitive
            and latency-critical applications.""",
            "metadata": {"source": "edge_ai.txt", "topic": "ai_deployment", "difficulty": "advanced"}
        },
        {
            "text": """Few-Shot Learning enables models to learn new concepts from very few examples. This is
            closer to how humans learn compared to traditional deep learning that requires large datasets.
            Meta-learning approaches train models to learn how to learn. Siamese networks learn similarity
            metrics between examples. Prototypical networks create prototype representations for each class.
            Few-shot learning is crucial for domains where labeled data is scarce or expensive to obtain,
            such as medical diagnosis or rare object recognition.""",
            "metadata": {"source": "few_shot_learning.txt", "topic": "machine_learning", "difficulty": "advanced"}
        },
        {
            "text": """Model Deployment involves taking a trained machine learning model and making it available
            for use in production environments. This includes model serialization, creating APIs for inference,
            containerization with Docker, orchestration with Kubernetes, and monitoring model performance.
            MLOps practices combine machine learning with DevOps to streamline the ML lifecycle. Considerations
            include scalability, latency, versioning, and continuous integration/deployment. Tools like
            TensorFlow Serving, TorchServe, and cloud platforms facilitate model deployment.""",
            "metadata": {"source": "model_deployment.txt", "topic": "ml_ops", "difficulty": "advanced"}
        },
        {
            "text": """Active Learning is a machine learning approach where the algorithm can query a user or
            oracle to label new data points. This is useful when labeling is expensive or time-consuming.
            The model identifies which unlabeled examples would be most informative if labeled and requests
            labels for those specific instances. Strategies include uncertainty sampling, query-by-committee,
            and expected model change. Active learning can significantly reduce the amount of labeled data
            needed to achieve good performance, making it valuable for real-world applications.""",
            "metadata": {"source": "active_learning.txt", "topic": "machine_learning", "difficulty": "advanced"}
        }
    ]

    return corpus
