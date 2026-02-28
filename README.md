# Patronas: Agentic RAG Backend

An autonomous LLM agent system designed to transform unstructured documents into dynamic, queryable knowledge. This backend was specifically built to parse, process, and accurately query the *Cyber Ireland 2022 Report*.

## Overview

This project implements a headless Python backend using FastAPI, LangChain, and ChromaDB. It moves beyond simple Retrieval-Augmented Generation (RAG) by utilizing a ReAct (Reasoning and Acting) agent framework, granting the system the autonomy to navigate data tables, verify citations, and execute complex mathematical operations.

## ⚙️ Setup and Execution

### Prerequisites

* **Python:** Version 3.12 or higher.
* **Ollama:** Must be installed and running locally to serve the underlying models.
* **Models Required:** Pull the following models via Ollama before running:
* `ollama pull qwen2.5:7b` (Core Agent LLM)
* `ollama pull nomic-embed-text` (Embeddings)
* `ollama pull llava` (Vision analysis for charts/images)



### Installation

1. Clone the repository and navigate to the project directory.
2. Install the package and its dependencies (defined in `pyproject.toml`):
```bash
pip install -e .

```



### Running the System

**1. Run the ETL Pipeline:**
Ingest the PDF, parse tables, process images, and populate the ChromaDB vector store.

```bash
run-etl --pdf path/to/kb.pdf

```

**2. Start the API Server:**
Launch the FastAPI application.

```bash
python main.py

```

*The API will be available at `http://0.0.0.0:8000*`.

**3. Run the Evaluation Suite (Moments of Truth):**
To run the automated tests for the three core assignment challenges (Verification, Data Synthesis, Forecasting) and generate the required trace logs:

```bash
python src/eval.py

```

*Traces will be saved to the `./logs` directory.*

---

## 🏗️ Architecture Justification

### 1. ETL Strategy: Docling + Multimodal Processing

Standard PDF parsers often destroy the structural integrity of tables. To ensure **Data Liquidity**, I utilized `docling`, which natively understands complex document layouts and exports tables directly into Markdown. To ensure no data was left behind, I implemented a multithreaded vision pipeline using `llava` to extract textual descriptions and data points from charts and images embedded in the report. All chunks are heavily enriched with metadata (`page_number`, `type`, `element_index`) to ensure the agent can provide verifiable citations.

### 2. Agent Framework: LangChain ReAct

RAG alone cannot answer comparative or forecasting questions. I implemented a ReAct (Thought → Action → Observation) agent loop. This forces the LLM to plan its approach, execute a tool, read the observation, and iteratively refine its context before attempting a final answer.

### 3. Toolset & Absolute Factual Accuracy

LLMs are notoriously unreliable at arithmetic. To guarantee mathematical accuracy for the Forecasting and Data Synthesis challenges, I explicitly denied the LLM the ability to do math "in its head" via the system prompt. Instead, it is equipped with dedicated, sandboxed Python execution tools (`calculate` and `calculate_cagr`). Furthermore, a `make_page_retriever_tool` allows the agent to fetch an entire page's context if a standard vector search lacks sufficient detail for a citation.

---

## ⚠️ Limitations & Production Scaling

### Current Weaknesses

* **Local Compute Bottlenecks:** Relying on local Ollama models (`qwen2.5:7b` and `llava`) introduces high latency. The multithreaded vision extraction during ETL is highly CPU/GPU intensive.
* **Context Window Limits:** While `qwen2.5:7b` is capable, complex multi-step reasoning traces can quickly consume the context window, potentially causing the agent to forget early observations.
* **Naive Chunking:** While Docling handles elements well, breaking text purely by document elements can occasionally sever the semantic connection between a paragraph and the table it describes.

### Scaling for Production

* **Model Upgrades:** Transition the core reasoning engine to a frontier model via API (e.g., GPT-4o or Claude 3.5 Sonnet) to drastically reduce latency and improve the reliability of tool calling.
* **Distributed Architecture:** Replace the local ChromaDB instance with a managed vector database (like Pinecone or Qdrant) capable of handling millions of documents concurrently.
* **Asynchronous Processing:** Move the ETL pipeline off the main API thread entirely. Use an asynchronous task queue like Celery and Redis to handle document ingestion, chunking, and vision processing in the background, rather than relying on FastAPI's `BackgroundTasks`.
