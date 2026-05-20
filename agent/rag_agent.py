# ================================================================
# agents/rag_agent.py - RAG (Retrieval Augmented Generation) Agent
#
# WHAT IS RAG?
# Instead of relying only on LLM knowledge, we:
# 1. Store hiring policies, rubrics, guidelines in a database
# 2. When needed, RETRIEVE the most relevant ones
# 3. Include them in the LLM prompt as context
#
# WHY HYBRID RETRIEVAL?
# Vector search (ChromaDB): finds semantically similar documents
# BM25 search: finds exact keyword matches
# Combining both = much better recall than either alone
#
# ALL RUNS LOCALLY - ChromaDB is a local vector database!
# ================================================================

import logging
from typing import List, Optional

import chromadb
from rank_bm25 import BM25Okapi

from schemas import RAGResult
from tools.embeddings import embed_text, embed_texts
from config import settings

logger = logging.getLogger(__name__)


class RAGAgent:
    """
    Retrieves relevant hiring policy documents using hybrid search.
    
    Usage:
        rag = RAGAgent()
        rag.index_documents(docs, sources)
        result = rag.retrieve("What are the interview guidelines?")
    """
    
    # ChromaDB collection name
    COLLECTION_NAME = "hiring_policies"
    
    def __init__(self):
        # Initialize ChromaDB (persistent local storage)
        self._chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        
        # Get or create collection
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        # BM25 state (rebuilt when documents are indexed)
        self._bm25_index: Optional[BM25Okapi] = None
        self._bm25_documents: List[str] = []
        self._bm25_sources: List[str] = []
        
        logger.info(f"RAG Agent initialized | ChromaDB: {settings.CHROMA_PERSIST_DIR}")
    
    def index_documents(self, documents: List[str], sources: List[str]):
        """
        Add documents to both ChromaDB (vector) and BM25 (keyword) indexes.
        
        Args:
            documents: List of text documents to index
            sources: List of source names (same length as documents)
        """
        if not documents:
            logger.warning("No documents to index!")
            return
        
        logger.info(f"Indexing {len(documents)} documents...")
        
        # ── Index in ChromaDB (vector search) ──────────────
        # Embed all documents (uses our cached local embeddings)
        embeddings = embed_texts(documents)
        
        # ChromaDB requires string IDs
        ids = [f"doc_{i}" for i in range(len(documents))]
        
        # Clear existing and re-add (simple approach for small datasets)
        try:
            existing = self._collection.get()
            if existing["ids"]:
                self._collection.delete(ids=existing["ids"])
        except Exception:
            pass
        
        self._collection.add(
            documents=documents,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{"source": src} for src in sources]
        )
        
        # ── Index in BM25 (keyword search) ─────────────────
        # Tokenize documents for BM25
        tokenized_docs = [doc.lower().split() for doc in documents]
        self._bm25_index = BM25Okapi(tokenized_docs)
        self._bm25_documents = documents
        self._bm25_sources = sources
        
        logger.info(f"✅ Indexed {len(documents)} documents in ChromaDB + BM25")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        method: str = "hybrid",
    ) -> RAGResult:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: The search query
            top_k: Number of documents to return
            method: "vector", "bm25", or "hybrid" (default)
        
        Returns:
            RAGResult with retrieved documents and sources
        """
        if not query.strip():
            return RAGResult(query=query, retrieval_method=method)
        
        if method == "vector":
            docs, sources = self._vector_search(query, top_k)
        elif method == "bm25":
            docs, sources = self._bm25_search(query, top_k)
        else:
            docs, sources = self._hybrid_search(query, top_k)
        
        if not docs:
            logger.warning(f"No documents retrieved for query: {query[:50]}")
            return RAGResult(query=query, retrieval_method=method)
        
        logger.debug(f"Retrieved {len(docs)} docs for: {query[:50]}")
        return RAGResult(
            query=query,
            documents=docs,
            sources=sources,
            retrieval_method=method,
        )
    
    def get_document_count(self) -> int:
        """Return number of indexed documents"""
        return self._collection.count()
    
    # ── Private search methods ──────────────────────────────
    
    def _vector_search(self, query: str, top_k: int) -> tuple:
        """ChromaDB semantic vector search"""
        try:
            query_embedding = embed_text(query)
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self._collection.count()),
            )
            docs = results["documents"][0] if results["documents"] else []
            sources = [m["source"] for m in results["metadatas"][0]] if results["metadatas"] else []
            return docs, sources
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return [], []
    
    def _bm25_search(self, query: str, top_k: int) -> tuple:
        """BM25 keyword search"""
        if not self._bm25_index or not self._bm25_documents:
            return [], []
        
        try:
            tokens = query.lower().split()
            scores = self._bm25_index.get_scores(tokens)
            
            # Get top-k indices by score
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            
            docs = [self._bm25_documents[i] for i in top_indices if scores[i] > 0]
            sources = [self._bm25_sources[i] for i in top_indices if scores[i] > 0]
            return docs, sources
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return [], []
    
    def _hybrid_search(self, query: str, top_k: int) -> tuple:
        """
        Combine vector + BM25 results.
        
        Strategy: Get results from both, merge by document content,
        deduplicate, and return top_k unique results.
        
        This gives us semantic understanding (vector) + keyword precision (BM25).
        """
        vector_docs, vector_sources = self._vector_search(query, top_k)
        bm25_docs, bm25_sources = self._bm25_search(query, top_k)
        
        # Merge and deduplicate (vector results first = higher priority)
        seen = set()
        merged_docs, merged_sources = [], []
        
        for doc, src in zip(vector_docs + bm25_docs, vector_sources + bm25_sources):
            # Use first 100 chars as dedup key
            key = doc[:100]
            if key not in seen:
                seen.add(key)
                merged_docs.append(doc)
                merged_sources.append(src)
                if len(merged_docs) >= top_k:
                    break
        
        return merged_docs, merged_sources