# AI Earnings RAG Pipeline

> An End-to-End Retrieval-Augmented Generation (RAG) system for question answering based on enterprise earnings call transcripts.

### Prerequisites

- [git](https://git-scm.com/install/) (for versioning)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (to manage python environment)
- [Ollama](https://ollama.com/) (Optional, for running local models like `gemma3:4b` or `llama3`)

### Initialization

1. Clone the repo.
2. `cd` into the directory (`ai-earnings`).
3. Run `uv sync` to install the dependencies in a separate environment.
4. Set up your environment variables if using OpenAI:
   ```bash
   export OPENAI_API_KEY="your-api-key"
   ```
   - or   
   ```bash
   # copy the `.env.example` file to `.env` and fill in your OpenAI API key.
   cp .env.example .env
   ```

### Start the Interactive RAG CLI

The system provides an interactive command-line interface to query the documents.

#### 1. To launch using OpenAI's models (default):

```bash
uv run cli.py
```

#### 2. To launch using a local model with Ollama (e.g. gemma3:4b):

```bash
# make sure ollama is running
# Skip --model flag to use default model (llama3)
uv run cli.py --dev --model gemma3:4b
```

### Run Evaluation Benchmarks

To check the system's performance on retrieval quality and answer relevance against predefined test cases:

```bash
uv run evaluation.py --dev --model gemma3:4b
```

## Project Insights

### Approach

The project follows an end-to-end RAG development lifecycle:

- **Document Ingestion**: Enterprise transcripts are loaded, cleaned, and chunked using a `RecursiveCharacterTextSplitter`. Chunk size is set to 1,000 with a 200 overlap to maintain context boundaries. Original dataframe metadata (such as company name and date) is preserved and attached to every chunk.
- **Embedding & Indexing**: Created dense embeddings using HuggingFace's lightweight `all-MiniLM-L6-v2` and pushed them into a persistent local `ChromaDB` vector store.
- **Retrieval Optimization**: Implemented a **Hybrid Search** approach, joining vector search (`ChromaDB`) with lexical keyword search (`BM25`) using an `EnsembleRetriever`.
- **Reranking**: Added a Cross-Encoder Reranker (`FlashRank`) to evaluate and select the absolute best `k=3` context chunks from the hybrid search retrievals, thereby fixing the "Lost in the Middle" context limit issue.
- **Answer Generation**: Designed a strict system prompt constraint that forces the LLM to only use the provided context and formally cite its sources. Supports both `langchain-openai` and `langchain-ollama`.
- **System Interface**: Extracted the backend into robust, class-based modules (`src/`) and created a user-friendly CLI. 

### Limitations Addressed

To ensure enterprise-grade accuracy, the basic initial system was upgraded to address:

- **Context Window Limits**: Moving away from solely relying on simple Dense Vector similarities, which struggle with exact keyword phrases, implemented Sparse Search (`BM25`) which handles numbers and acronyms accurately.
- **LLM Reasoning Dilution**: Supplying an LLM with 15 loosely relevant chunks degrades reasoning. The `FlashRank` pipeline compresses results to the sharpest top 3 pieces of context.
