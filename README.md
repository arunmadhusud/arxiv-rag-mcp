# arxiv-rag-mcp

A multimodal RAG - MCP server for research paper reading assistance. Ingest PDFs from local files or arXiv, then semantically search or ask queries on the papers.

## Features

- Ingest papers from local PDFs or arXiv URLs/IDs
- Multimodal processing: extracts both text and images from papers
- Semantic search with re-ranking for better results
- Image understanding via vision LLM summaries

## Architecture

### PDF Processing
- **Unstructured** - Parses PDFs, extracts text chunks and images
- **Groq (LLaMA-4-Scout)** - Summarizes extracted images into searchable text descriptions

### Embeddings and Search
- **Qwen3-Embedding-0.6B** - Sentence embeddings for semantic search
- **Jina Reranker v3** - Re-ranks retrieved candidates for improved relevance
- **ChromaDB** - Vector database for storing and querying embeddings

### Storage
- **ChromaDB** - Persists text chunks and image summaries as vectors
- **SQLite** - Stores original base64 images separately (with in-memory cache for fast retrieval)

## Tools

| Tool | Description |
|------|-------------|
| `ingest_paper` | Add a PDF to the knowledge base (local path or arXiv ID/URL) |
| `search` | Semantic search across ingested papers |
| `list_papers` | Show all ingested papers with statistics |
| `delete_paper` | Remove a paper from the knowledge base |

## Setup

### Prerequisites

- Python 3.11+
- Groq API key

### Installation

```bash
git clone https://github.com/yourusername/arxiv-rag-mcp.git
cd arxiv-rag-mcp

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file:

```bash
GROQ_API_KEY=your_groq_api_key_here
```

## Running the Server

### Option 1: Python directly

```bash
python server.py
```

Server starts at `http://0.0.0.0:8080`

### Option 2: Docker

Build the image:

```bash
docker build -t mcp_server:latest .
```

Run the container:

```bash
docker run -d -p 8080:8080 \
  -e GROQ_API_KEY=your_groq_api_key_here \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -v $(pwd)/image_store.db:/app/image_store.db \
  -v $(pwd)/hf_cache:/root/.cache/huggingface \
  mcp_server:latest
```

Volume mounts:
- `chroma_db` - Persists vector database
- `image_store.db` - Persists image storage
- `hf_cache` - Caches model weights (Qwen, Jina) to avoid re-downloading

## Client Setup (VS Code)

1. Install the Continue extension (or any MCP-compatible extension)

2. Create `.vscode/mcp.json` in your workspace:

```json
{
  "servers": {
    "arxiv-rag": {
      "type": "http",
      "url": "http://localhost:8080/mcp"
    }
  }
}
```

3. Start the server (Python or Docker)

4. Open VS Code command palette and connect to the MCP server

## Usage Examples

Once connected, you can use natural language with your AI assistant:

**Ingest a paper from arXiv:**
> "Ingest the paper 2401.04088 from arXiv"

**Ingest a local PDF:**
> "Add the paper at /path/to/paper.pdf to the knowledge base"

**Search across papers:**
> "Search for information about attention mechanisms"

**List ingested papers:**
> "Show me all the papers in the knowledge base"

**Delete a paper:**
> "Remove the paper arxiv_2401_04088 from the knowledge base"


## Project Structure

```
arxiv-rag-mcp/
├── server.py           # MCP server, tools, and state management
├── utils.py            # Helper functions (PDF processing, image summarization)
├── requirements.txt    # Python dependencies (CPU)
├── Dockerfile          # Container configuration
├── .env.example        # Environment variables template
└── README.md
```
