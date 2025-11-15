# Agent Memory System - Assignment 6

**Student:** Hassan Khalil
**Student ID:** 202300935
**Course:** EECE 503P - Fall 2025-26
**Institution:** American University of Beirut

---

## Overview

A complete implementation of an LLM agent with **short-term memory (STM)**, **long-term memory (LTM)**, **entity memory**, and **Retrieval-Augmented Generation (RAG)**. This project includes 4 comprehensive ablation studies to evaluate design choices.

### What's Implemented

✅ **Short-Term Memory (STM)** - Token-budgeted working memory with rolling buffer
✅ **Long-Term Memory (LTM)** - SQLite persistence with salience scoring
✅ **Entity Memory** - JSON-based entity tracking
✅ **RAG Pipeline** - Complete document chunking, embedding, and retrieval
✅ **2 Chunking Strategies** - Fixed-size and Recursive
✅ **2 Embedding Models** - text-embedding-3-small and large
✅ **26-Document Corpus** - AI/ML topics
✅ **20 Evaluation Questions** - With gold answers
✅ **All Metrics** - Hit Rate@k, MRR, Semantic Similarity, Latency
✅ **4 Ablation Studies** - With progress tracking and visualization

---

## Quick Start

### 1. Clone and Install

```bash
git clone <your-repo-url>
cd c6-demo
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file:
```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=your-api-key-here
```

### 3. Test Components (No API Key Needed)

```bash
python test_components.py
```

Expected output: `[SUCCESS] ALL TESTS PASSED!`

### 4. Run Quick Demo

```bash
python demo.py
```

This will:
- Ingest 26 documents into the vector store
- Answer 3 sample questions
- Show all memory systems working (STM, LTM, Entity Memory)
- Display retrieval statistics

**Time:** ~2-3 minutes | **Cost:** ~$0.10

### 5. Run Ablation Studies

```bash
# Run all 4 ablations (recommended)
python run_experiments.py --ablation all

# Or run individual ablations
python run_experiments.py --ablation a  # Chunk size comparison
python run_experiments.py --ablation b  # Chunking strategy
python run_experiments.py --ablation c  # Embedding models
python run_experiments.py --ablation d  # Memory policy
```

**Time:** ~15-25 minutes for all | **Cost:** ~$1.00

---

## Project Structure

```
c6-demo/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config.yaml              # Configuration
├── .env.example             # API key template
├── demo.py                  # Quick demo script
├── run_experiments.py       # Run ablation studies
├── test_components.py       # Component tests
├── data/                    # Data directory (auto-created)
├── results/                 # Experiment results (auto-created)
│   ├── ablation_a/         # Chunk size results
│   ├── ablation_b/         # Chunking strategy results
│   ├── ablation_c/         # Embedding model results
│   └── ablation_d/         # Memory policy results
└── src/                     # Source code
    ├── memory/              # STM, LTM, Entity Memory
    │   ├── short_term_memory.py
    │   ├── long_term_memory.py
    │   └── entity_memory.py
    ├── rag/                 # RAG components
    │   ├── chunking.py      # Chunking strategies
    │   ├── embeddings.py    # Embedding managers
    │   ├── vector_store.py  # ChromaDB integration
    │   └── retriever.py     # Retrieval logic
    ├── agent.py             # Main agent implementation
    ├── ingestion.py         # Document ingestion + 26-doc corpus
    └── evaluation.py        # Metrics + 20 evaluation questions
```

---

## Ablation Studies

### A. Chunk Size (256 vs 1024 tokens)
Evaluates impact of chunk size on retrieval precision and context.

### B. Chunking Strategy (Fixed vs Recursive)
Compares fixed-size chunking vs semantic-boundary-aware recursive chunking.

### C. Embedding Models (Small vs Large)
Compares `text-embedding-3-small` (1536d) vs `text-embedding-3-large` (3072d).

### D. Memory Policy (STM-only vs STM+LTM)
Evaluates benefit of persistent long-term memory.

---

## Evaluation Metrics

### Retrieval Quality
- **Hit Rate@k** - Did a relevant document appear in top-k results?
- **MRR (Mean Reciprocal Rank)** - Average rank of first relevant document

### Answer Quality
- **Semantic Similarity** - Cosine similarity to gold answer

### Performance
- **Latency** - P50 and P95 response times
- **Cost** - Estimated API costs (embeddings + completions)

---

## Results

After running experiments, results are saved in:

```
results/
├── ablation_a/
│   ├── chunk_size_256.json
│   ├── chunk_size_1024.json
│   └── ablation_a_comparison.json
├── ablation_b/
│   └── ...
├── ablation_c/
│   └── ...
└── ablation_d/
    └── ...
```

Each JSON file contains:
- Individual question results
- Aggregate metrics (hit rate, MRR, similarity, latency)
- Configuration parameters
- Token usage and cost estimates

---

## Configuration

Edit `config.yaml` to customize:

```yaml
stm:
  max_tokens: 2000        # Token budget for STM
  window_size: 10         # Recent messages to keep

ltm:
  write_policy:
    salience_threshold: 0.7  # Minimum score to save

rag:
  chunking:
    fixed:
      chunk_size: 256
      chunk_overlap: 50

  embeddings:
    config_1:
      model: "text-embedding-3-small"
    config_2:
      model: "text-embedding-3-large"

  retrieval:
    top_k: 5
```

---

## Using the Agent Programmatically

```python
from src.memory import ShortTermMemory, LongTermMemory, EntityMemory
from src.rag import FixedChunker, EmbeddingManager, VectorStoreManager, Retriever
from src.agent import MemoryAgent
from src.ingestion import DocumentIngestionPipeline, load_sample_corpus

# Create components
chunker = FixedChunker(chunk_size=256, chunk_overlap=50)
embedding_manager = EmbeddingManager(model="text-embedding-3-small")
vector_store = VectorStoreManager(collection_name="docs")

# Ingest corpus
corpus = load_sample_corpus()
pipeline = DocumentIngestionPipeline(chunker, embedding_manager, vector_store)
pipeline.ingest_documents(corpus)

# Create agent
retriever = Retriever(vector_store, embedding_manager, top_k=5)
stm = ShortTermMemory(max_tokens=2000)
ltm = LongTermMemory(db_path="data/ltm.db")
entity_memory = EntityMemory(storage_path="data/entities.json")

agent = MemoryAgent(
    retriever=retriever,
    stm=stm,
    ltm=ltm,
    entity_memory=entity_memory,
    use_ltm=True,
    use_entity_memory=True
)

# Ask questions
response = agent.answer("What is machine learning?", return_context=True)
print(response["answer"])
print(f"Retrieved: {response['retrieved_docs_count']} docs")
print(f"Tokens: {response['tokens_used']['total']}")
```

---

## Troubleshooting

### API Key Issues
If you see authentication errors:
```bash
# Make sure .env has your valid key
cat .env  # Should show: OPENAI_API_KEY=sk-...

# Or set it temporarily
export OPENAI_API_KEY="your-key-here"  # Linux/Mac
$env:OPENAI_API_KEY="your-key-here"    # Windows PowerShell
```

### ChromaDB/Vector Store Issues
```bash
# Clear and restart
rm -rf data/
python demo.py
```

### Dependencies
```bash
# Reinstall if needed
pip install -r requirements.txt --upgrade
```



## Features Implemented

✅ Token-budgeted Short-Term Memory
✅ Persistent Long-Term Memory with salience scoring
✅ Entity Memory with relationship tracking
✅ Multiple chunking strategies (Fixed, Recursive, Structure-aware)
✅ Multiple embedding models (OpenAI small/large)
✅ ChromaDB vector storage with persistence
✅ Complete evaluation framework
✅ 4 comprehensive ablation studies
✅ Progress tracking for experiments
✅ 26-document AI/ML corpus
✅ 20 evaluation questions with gold answers
✅ Cost and latency tracking

