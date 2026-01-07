import os
import re
import torch
import uuid
import asyncio
import sqlite3
import httpx
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass
from contextlib import asynccontextmanager, contextmanager

from dotenv import load_dotenv
from groq import Groq
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from transformers import AutoModel
from unstructured.partition.pdf import partition_pdf

from fastmcp import FastMCP
from fastmcp.server.context import Context
from fastmcp.dependencies import CurrentContext

from utils import get_images_base64, summarize_image, clean_text

load_dotenv()


@dataclass
class RAGState:
    db_path: str
    groq_client: Groq = None
    chroma_collection: any = None
    reranker: any = None
    device: str = "cpu"
    _image_cache: dict = None  

    def __post_init__(self):
        self._image_cache = {}

    @contextmanager
    def get_db(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def init_db(self):
        """Create table for image storage"""
        with self.get_db() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL,
                    content TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_paper_id ON images(paper_id)")
            conn.commit()

    def store_image(self, img_id: str, paper_id: str, base64_content: str):
        """Store image in SQLite and cache"""
        with self.get_db() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO images (id, paper_id, content) VALUES (?, ?, ?)",
                (img_id, paper_id, base64_content)
            )
            conn.commit()
        self._image_cache[img_id] = base64_content

    def get_image(self, img_id: str) -> str | None:
        """Get image from cache or SQLite"""
        if img_id in self._image_cache:
            return self._image_cache[img_id]
        
        with self.get_db() as conn:
            row = conn.execute(
                "SELECT content FROM images WHERE id = ?", (img_id,)
            ).fetchone()
        
        if row:
            self._image_cache[img_id] = row[0]
            return row[0]
        
        return None

    def delete_paper_images(self, paper_id: str) -> int:
        """Delete all images for a paper"""
        with self.get_db() as conn:
            rows = conn.execute(
                "SELECT id FROM images WHERE paper_id = ?", (paper_id,)
            ).fetchall()
            
            for (img_id,) in rows:
                self._image_cache.pop(img_id, None)
            
            cursor = conn.execute("DELETE FROM images WHERE paper_id = ?", (paper_id,))
            conn.commit()
            return cursor.rowcount


# Global state
state: RAGState = None


@asynccontextmanager
async def app_lifespan(server: FastMCP):
    """Initialize RAG components on startup, cleanup on shutdown"""
    global state
    print("Initializing Research Paper Assistant MCP Server...")    

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is required")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Using device: {device}")
    
    groq_client = Groq(api_key=api_key)
    print("  Groq client initialized")

    # Initialize ChromaDB with SentenceTransformer embedding
    persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    chroma_client = chromadb.PersistentClient(path=persist_dir)

    print("  Loading embedding model (Qwen3-Embedding-0.6B)...")
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name="Qwen/Qwen3-Embedding-0.6B",
        device=device
    )

    collection = chroma_client.get_or_create_collection(
        name=os.getenv("COLLECTION_NAME", "research_papers"),
        embedding_function=embedding_function
    )
    print(f"  ChromaDB collection ready ({collection.count()} existing documents)")

    db_path = os.getenv("CONTENT_DB_PATH", "./image_store.db")

    print("  Loading reranker (jina-reranker-v3)...")
    reranker = AutoModel.from_pretrained(
        'jinaai/jina-reranker-v3',
        torch_dtype="auto",
        trust_remote_code=True,
    )
    reranker.eval()
    print("  Reranker loaded")

    state = RAGState(
        db_path=db_path,
        groq_client=groq_client,
        chroma_collection=collection,
        reranker=reranker,
        device=device,
    )
    state.init_db()
    print(f"  SQLite image store ready at {db_path}")
    
    print("Research Paper Assistant ready!\n")
    
    yield
    
    print("\nShutting down...")


mcp = FastMCP(
    name="Research Paper Assistant",
    instructions="""
    Multimodal RAG for research papers. Available tools:
    - ingest_paper: Add a PDF to the knowledge base
    - search: Semantic search across papers
    - list_papers: Show all ingested papers
    - delete_paper: Remove a paper
    """,
    lifespan=app_lifespan
)


# ============== MCP TOOLS ==============
@mcp.tool
async def ingest_paper(
    source: str, 
    paper_id: Optional[str] = None,
    ctx: Context = CurrentContext()
) -> dict:
    """
    Ingest a research paper into the knowledge base.
    
    Args:
        source: Either a local file path OR an arXiv URL/ID
                Examples: "paper.pdf", "https://arxiv.org/abs/2401.04088", "2401.04088"
        paper_id: Optional custom ID (defaults to filename or arxiv ID)
        
    Returns:
        Status with counts of ingested text chunks and images
    """
    global state

    # Check if source is an arXiv reference
    arxiv_match = re.search(r'(\d{4}\.\d{4,5}(?:v\d+)?)', source)
    
    if arxiv_match:
        # Download from arXiv
        arxiv_id = arxiv_match.group(1)
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        local_path = Path(f"{arxiv_id}.pdf")
        
        if paper_id is None:
            paper_id = f"arxiv_{arxiv_id.replace('.', '_')}"
        
        try:
            await ctx.info(f"Downloading from arXiv: {pdf_url}")
            async with httpx.AsyncClient(follow_redirects=True, timeout=60.0) as client:
                response = await client.get(pdf_url)
                response.raise_for_status()
                local_path.write_bytes(response.content)
            await ctx.debug(f"Downloaded {len(response.content) / 1024:.1f} KB")
        except httpx.HTTPError as e:
            await ctx.error(f"arXiv download failed: {e}")
            return {"status": "error", "message": f"arXiv download failed: {e}"}
        
        path = local_path
    else:
        # Local file path
        path = Path(source)
        if not path.exists():
            await ctx.error(f"File not found: {source}")
            return {"status": "error", "message": f"File not found: {source}"}
        if paper_id is None:
            paper_id = path.stem.replace(" ", "_").lower()
    
    if path.suffix.lower() != ".pdf":
        await ctx.error("Only PDF files are supported")
        return {"status": "error", "message": "Only PDF files are supported"}

    try:
        # Extract content using unstructured
        await ctx.info(f"Extracting content from {path.name}...")
        chunks = await asyncio.to_thread(
            partition_pdf,
            filename=str(path),
            infer_table_structure=True,
            strategy="fast",
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
            chunking_strategy="by_title",
            max_characters=4000,
            combine_text_under_n_chars=1000,
            new_after_n_chars=2000,
        )

        texts = [chunk for chunk in chunks if "CompositeElement" in str(type(chunk))]
        images = get_images_base64(chunks)
        await ctx.info(f"Found {len(texts)} text chunks and {len(images)} images")

        # Summarize images
        await ctx.info("Summarizing images...")
        image_summaries = []
        for i, img_b64 in enumerate(images):
            summary = await asyncio.to_thread(summarize_image, state.groq_client, img_b64)
            image_summaries.append(summary)
            if (i + 1) % 3 == 0:
                await ctx.debug(f"Processed {i + 1}/{len(images)} images")

        # Generate IDs and store
        doc_ids = [f"{paper_id}_text_{uuid.uuid4().hex[:8]}" for _ in texts]
        image_ids = [f"{paper_id}_img_{uuid.uuid4().hex[:8]}" for _ in images]
        
        for img_id, img_b64 in zip(image_ids, images):
            state.store_image(img_id, paper_id, img_b64)
            
        await ctx.info("Storing in vector database...")
        if texts:
            state.chroma_collection.upsert(
                ids=doc_ids,
                documents=[clean_text(str(text)) for text in texts],
                metadatas=[{"paper_id": paper_id, "type": "text"} for _ in doc_ids]
            )
        
        if image_summaries:
            state.chroma_collection.upsert(
                ids=image_ids,
                documents=image_summaries,
                metadatas=[{"paper_id": paper_id, "type": "image"} for _ in image_ids]
            )
        
        await ctx.info(f"Successfully ingested '{paper_id}'")
        
        return {
            "status": "success",
            "paper_id": paper_id,
            "source": str(path),
            "text_chunks": len(texts),
            "images": len(images),
        }
        
    except Exception as e:
        await ctx.error(f"Ingestion failed: {str(e)}")
        return {"status": "error", "message": str(e)}


@mcp.tool
async def search(
    query: str, 
    top_k: int = 6, 
    paper_id: Optional[str] = None,
    ctx: Context = CurrentContext()
) -> List[dict]:
    """
    Search across ingested papers using semantic search with re-ranking.
    
    Args:
        query: Natural language search query
        top_k: Number of results to return (default: 6)
        paper_id: Optional - filter results to a specific paper
        
    Returns:
        List of relevant chunks with original content (text or base64 image)
    """
    global state
    
    try:
        where_filter = {"paper_id": paper_id} if paper_id else None
        
        # Stage 1: Retrieve more candidates (2-3x top_k)
        retrieve_k = max(top_k * 2, 15)
        
        await ctx.debug(f"Searching for: '{query}' (retrieving {retrieve_k} candidates)")
        
        results = state.chroma_collection.query(
            query_texts=[query],
            n_results=retrieve_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # Build candidates list
        candidates = []
        for doc_id, doc, metadata in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0]
        ):
            candidates.append({
                "id": doc_id,
                "doc": doc,
                "metadata": metadata
            })
        
        # Stage 2: Re-rank with jina-reranker-v3
        if candidates:
            await ctx.debug(f"Re-ranking {len(candidates)} candidates")
            docs_text = [c["doc"] for c in candidates]
            rerank_results = state.reranker.rerank(query, docs_text, top_n=top_k)
            
            # Map re-ranked results back to candidates
            formatted = []
            for r in rerank_results:
                idx = r["index"]
                c = candidates[idx]
                
                result = {
                    "id": c["id"],
                    "type": c["metadata"].get("type", "unknown"),
                    "paper_id": c["metadata"].get("paper_id", "unknown"),
                    "score": float(r["relevance_score"]),
                }
                
                if c["metadata"].get("type") == "text":
                    result["content"] = c["doc"]
                else:
                    image_data = state.get_image(c["id"])
                    if image_data:
                        result["image_base64"] = image_data
                
                formatted.append(result)
            
            await ctx.info(f"Found {len(formatted)} results")
            return formatted
        
        await ctx.info("No results found")
        return []
        
    except Exception as e:
        await ctx.error(f"Search failed: {str(e)}")
        return [{"error": str(e)}]


@mcp.tool
async def list_papers(ctx: Context = CurrentContext()) -> dict:
    """
    List all ingested papers and their statistics.
    
    Returns:
        Dictionary with paper IDs and chunk counts
    """
    global state
    
    try:
        all_docs = state.chroma_collection.get(include=["metadatas"])
        
        papers = {}
        for metadata in all_docs["metadatas"]:
            pid = metadata.get("paper_id", "unknown")
            doc_type = metadata.get("type", "unknown")
            
            if pid not in papers:
                papers[pid] = {"text_chunks": 0, "images": 0}
            
            if doc_type == "text":
                papers[pid]["text_chunks"] += 1
            elif doc_type == "image":
                papers[pid]["images"] += 1
        
        await ctx.info(f"Found {len(papers)} papers with {len(all_docs['metadatas'])} total chunks")
        
        return {
            "total_papers": len(papers),
            "total_chunks": len(all_docs["metadatas"]),
            "papers": papers
        }
        
    except Exception as e:
        await ctx.error(f"Failed to list papers: {str(e)}")
        return {"error": str(e)}


@mcp.tool
async def delete_paper(paper_id: str, ctx: Context = CurrentContext()) -> dict:
    """
    Delete a paper and all its chunks from the knowledge base.
    
    Args:
        paper_id: The ID of the paper to delete
        
    Returns:
        Deletion status
    """
    global state
    
    try:
        await ctx.info(f"Deleting paper: {paper_id}")
        
        results = state.chroma_collection.get(
            where={"paper_id": paper_id},
            include=["metadatas"]
        )
        
        ids_to_delete = results["ids"]
        
        if not ids_to_delete:
            await ctx.warning(f"No paper found with ID: {paper_id}")
            return {"status": "not_found", "message": f"No paper found with ID: {paper_id}"}
        
        # Delete from ChromaDB
        state.chroma_collection.delete(ids=ids_to_delete)
        
        # Delete images from SQLite
        state.delete_paper_images(paper_id)
        
        await ctx.info(f"Deleted {len(ids_to_delete)} chunks for '{paper_id}'")
        
        return {
            "status": "success",
            "paper_id": paper_id,
            "deleted_chunks": len(ids_to_delete)
        }
        
    except Exception as e:
        await ctx.error(f"Delete failed: {str(e)}")
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    port = int(os.environ.get('PORT', 8080))

    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=port,  
        log_level="debug",
    )