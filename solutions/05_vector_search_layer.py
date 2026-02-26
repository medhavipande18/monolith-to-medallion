"""
solutions/05_vector_search_layer.py

Paper Reference: Section 5.1 — The AI Readiness Deficit
Solution: Vector Search Infrastructure — embedding pipeline + semantic search
          enabling RAG (Retrieval-Augmented Generation) and similarity search.

Problem Being Solved:
    Traditional SQL queries match on exact values. AI workloads require
    semantic matching — finding records that are conceptually similar, not
    just lexically identical. This requires:

    1. Embedding pipeline: convert text/images/records into dense vectors
    2. Vector index: efficient nearest-neighbor search over millions of vectors
    3. Serving layer: sub-100ms retrieval for real-time AI applications

    Netflix's Multimodal Data Lake (built on LanceDB) sustains 20,000+ QPS
    of vector search across video, audio, and subtitle embeddings.
    This code demonstrates the same pattern for a product catalog use case.

Use Cases This Enables:
    - Semantic product search ("find shoes similar to this image")
    - Customer segment discovery (cluster customers by behavioral embeddings)
    - RAG pipelines (retrieve relevant context for LLM responses)
    - Anomaly detection (flag records far from their cluster centroid)

Dependencies:
    pip install lancedb sentence-transformers numpy pandas
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import logging
import json
import math

logger = logging.getLogger(__name__)


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass
class VectorSearchConfig:
    # Storage (LanceDB supports local, S3, Azure, GCS)
    vector_db_path: str = "s3://data-lake/vector-store/"
    table_name: str = "product_embeddings"

    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384              # dimension for all-MiniLM-L6-v2
                                          # use 1536 for OpenAI text-embedding-3-small

    # Search
    default_top_k: int = 10              # default number of results to return
    similarity_threshold: float = 0.75   # minimum cosine similarity to include in results

    # Indexing
    index_type: str = "IVF_PQ"          # IVF_PQ for large datasets; FLAT for <100k records
    num_partitions: int = 256            # IVF partitions — sqrt(num_records) is a good default


config = VectorSearchConfig()


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class Product:
    """Source record from the Silver layer."""
    product_id: str
    name: str
    description: str
    category: str
    brand: str
    price_usd: float
    tags: list[str] = field(default_factory=list)


@dataclass
class ProductEmbedding:
    """A product record augmented with its embedding vector."""
    product_id: str
    name: str
    category: str
    price_usd: float
    embedding: list[float]              # dense vector representation
    embedded_text: str                  # the text that was embedded (for debugging)
    embedded_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class SearchResult:
    """A single search result with similarity score."""
    product_id: str
    name: str
    category: str
    price_usd: float
    similarity_score: float             # cosine similarity [0, 1] — 1 = identical
    rank: int


# ── Embedding Utilities ───────────────────────────────────────────────────────

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Compute cosine similarity between two vectors.
    In production, LanceDB / Pinecone handles this internally.
    Included here for transparency and testing.
    """
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_embedding_text(product: Product) -> str:
    """
    Construct the text representation to embed for a product.
    What you embed and how you format it significantly impacts retrieval quality.

    Design decisions:
    - Include category and brand for semantic structure
    - Include tags for attribute-based retrieval
    - Weight name more heavily by repeating it (simple but effective)
    - Exclude price — price is a filter, not a semantic property
    """
    tags_str = ", ".join(product.tags) if product.tags else ""
    return (
        f"{product.name}. {product.name}. "          # repeat name for weight
        f"Category: {product.category}. "
        f"Brand: {product.brand}. "
        f"Description: {product.description}. "
        f"Tags: {tags_str}"
    ).strip()


class EmbeddingModel:
    """
    Wrapper around an embedding model.

    In production:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.embedding_model)
        embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)

    Here we simulate embeddings using a deterministic hash function
    so the code runs without GPU/model download.
    """

    def __init__(self, model_name: str, dim: int):
        self.model_name = model_name
        self.dim = dim
        logger.info(f"Embedding model: {model_name} (dim={dim})")

    def encode(self, texts: list[str]) -> list[list[float]]:
        """
        Encode a list of texts into embedding vectors.

        Production (sentence-transformers):
            return self.model.encode(texts, normalize_embeddings=True).tolist()

        Here: deterministic pseudorandom vectors for demonstration.
        """
        embeddings = []
        for text in texts:
            # Deterministic hash-based pseudo-embedding (demo only)
            seed = hash(text) % (2**31)
            vec = []
            for i in range(self.dim):
                seed = (seed * 1664525 + 1013904223) % (2**32)
                val = (seed / (2**32)) * 2 - 1   # normalize to [-1, 1]
                vec.append(val)
            # L2 normalize
            norm = math.sqrt(sum(v * v for v in vec))
            vec = [v / norm for v in vec]
            embeddings.append(vec)
        return embeddings


# ── Embedding Pipeline ────────────────────────────────────────────────────────

class EmbeddingPipeline:
    """
    Batch pipeline: reads products from Silver layer, computes embeddings,
    writes to the vector store.

    In production, this runs as a scheduled Spark job or Airflow task.
    Incremental updates use Change Data Capture to embed only new/changed records.
    """

    def __init__(self, model: EmbeddingModel):
        self.model = model

    def run(self, products: list[Product], batch_size: int = 64) -> list[ProductEmbedding]:
        """
        Embed a list of products in batches.

        Production pseudocode (PySpark):

            products_df = spark.read.format("iceberg").load("s3://silver/products/")
            # Process in batches using pandas_udf for GPU efficiency
            @pandas_udf("array<float>")
            def embed_batch(texts: pd.Series) -> pd.Series:
                return pd.Series(model.encode(texts.tolist()))

            embedded_df = products_df.withColumn(
                "embedding", embed_batch(col("embedding_text"))
            )
            embedded_df.write.format("lance").save(config.vector_db_path)
        """
        results = []

        # Build texts first
        texts = [build_embedding_text(p) for p in products]

        # Embed in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_products = products[i:i + batch_size]
            batch_embeddings = self.model.encode(batch_texts)

            for product, embedding, text in zip(batch_products, batch_embeddings, batch_texts):
                results.append(ProductEmbedding(
                    product_id=product.product_id,
                    name=product.name,
                    category=product.category,
                    price_usd=product.price_usd,
                    embedding=embedding,
                    embedded_text=text,
                ))

        logger.info(f"Embedded {len(results)} products (batch_size={batch_size})")
        return results


# ── Vector Store ──────────────────────────────────────────────────────────────

class VectorStore:
    """
    Vector store for product embeddings.

    In production, use LanceDB (open source, S3-native):

        import lancedb
        db = lancedb.connect(config.vector_db_path)

        # Write
        table = db.create_table(config.table_name, data=records_as_dicts)

        # Index (for >100k records)
        table.create_index(num_partitions=256, num_sub_vectors=96)

        # Search
        results = table.search(query_vector).limit(10).to_pandas()

    Here implemented as an in-memory store for demonstration.
    """

    def __init__(self, cfg: VectorSearchConfig):
        self.cfg = cfg
        self._records: list[ProductEmbedding] = []

    def write(self, embeddings: list[ProductEmbedding]) -> None:
        """Upsert embeddings into the vector store."""
        existing_ids = {r.product_id for r in self._records}
        new_count = 0
        update_count = 0

        for emb in embeddings:
            if emb.product_id in existing_ids:
                self._records = [r for r in self._records if r.product_id != emb.product_id]
                update_count += 1
            else:
                new_count += 1
            self._records.append(emb)

        logger.info(f"Vector store: {new_count} inserted, {update_count} updated. "
                    f"Total: {len(self._records)}")

    def search(
        self,
        query_vector: list[float],
        top_k: Optional[int] = None,
        filter_category: Optional[str] = None,
        max_price: Optional[float] = None,
    ) -> list[SearchResult]:
        """
        Semantic nearest-neighbor search with optional metadata filters.

        In LanceDB:
            results = (
                table.search(query_vector)
                     .where(f"category = '{filter_category}' AND price_usd <= {max_price}")
                     .limit(top_k)
                     .to_pandas()
            )

        The power of a vector DB: filters run AFTER ANN search (approximate
        nearest neighbor), not before — so filtering never hurts recall.
        """
        k = top_k or self.cfg.default_top_k

        # Apply metadata pre-filters (in production: post-filter in LanceDB)
        candidates = self._records
        if filter_category:
            candidates = [r for r in candidates if r.category == filter_category]
        if max_price:
            candidates = [r for r in candidates if r.price_usd <= max_price]

        # Compute similarity
        scored = []
        for record in candidates:
            sim = cosine_similarity(query_vector, record.embedding)
            if sim >= self.cfg.similarity_threshold:
                scored.append((sim, record))

        # Sort by similarity descending
        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            SearchResult(
                product_id=rec.product_id,
                name=rec.name,
                category=rec.category,
                price_usd=rec.price_usd,
                similarity_score=round(sim, 4),
                rank=rank + 1,
            )
            for rank, (sim, rec) in enumerate(scored[:k])
        ]

    def search_by_text(
        self,
        query_text: str,
        model: EmbeddingModel,
        top_k: Optional[int] = None,
        **filters
    ) -> list[SearchResult]:
        """
        Convenience method: embed a text query, then search.
        This is what the API endpoint calls.
        """
        query_vector = model.encode([query_text])[0]
        return self.search(query_vector, top_k=top_k, **filters)


# ── RAG Helper ────────────────────────────────────────────────────────────────

def build_rag_context(search_results: list[SearchResult], max_results: int = 5) -> str:
    """
    Format search results as context for an LLM prompt.
    This is the retrieval step in Retrieval-Augmented Generation.

    Usage:
        context = build_rag_context(results)
        prompt = f"Based on these products:\\n{context}\\n\\nAnswer: {user_question}"
        response = llm.complete(prompt)
    """
    if not search_results:
        return "No relevant products found."

    lines = ["Relevant products from catalog:"]
    for r in search_results[:max_results]:
        lines.append(
            f"  [{r.rank}] {r.name} (ID: {r.product_id}) — "
            f"{r.category} — ${r.price_usd:.2f} — similarity: {r.similarity_score:.3f}"
        )
    return "\n".join(lines)


# ── Main: demo ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Vector Search Layer Demo")
    print("=" * 50)

    # Sample product catalog
    products = [
        Product("P-001", "Running Pro X", "Lightweight marathon running shoe", "footwear", "Nike",
                129.99, ["running", "marathon", "lightweight", "breathable"]),
        Product("P-002", "Trail Blazer 2000", "Off-road hiking boot with ankle support", "footwear",
                "Merrell", 189.99, ["hiking", "trail", "waterproof", "ankle-support"]),
        Product("P-003", "Urban Runner", "Casual everyday sneaker for city use", "footwear",
                "Adidas", 89.99, ["casual", "urban", "everyday", "comfort"]),
        Product("P-004", "Speed Insole Pro", "Performance insole for running shoes", "accessories",
                "Superfeet", 49.99, ["insole", "running", "support", "performance"]),
        Product("P-005", "Yoga Mat Premium", "Non-slip yoga mat 6mm thickness", "fitness",
                "Manduka", 79.99, ["yoga", "mat", "non-slip", "fitness"]),
        Product("P-006", "Road Racer Elite", "Competitive road cycling shoe", "footwear",
                "Shimano", 249.99, ["cycling", "road", "competitive", "carbon-sole"]),
    ]

    # Initialize model and pipeline
    model = EmbeddingModel(config.embedding_model, config.embedding_dim)
    pipeline = EmbeddingPipeline(model)
    store = VectorStore(config)

    # Embed and store
    embeddings = pipeline.run(products)
    store.write(embeddings)

    # Semantic search
    print("\n── Semantic Search: 'lightweight shoe for long distance running' ──")
    results = store.search_by_text(
        "lightweight shoe for long distance running",
        model=model,
        top_k=3
    )
    for r in results:
        print(f"  #{r.rank} [{r.similarity_score:.4f}] {r.name} — ${r.price_usd}")

    print("\n── Filtered Search: footwear only, max $150 ──────────────────────")
    results_filtered = store.search_by_text(
        "athletic footwear for sport",
        model=model,
        top_k=5,
        filter_category="footwear",
        max_price=150.0
    )
    for r in results_filtered:
        print(f"  #{r.rank} [{r.similarity_score:.4f}] {r.name} — ${r.price_usd}")

    print("\n── RAG Context (for LLM prompt) ──────────────────────────────────")
    context = build_rag_context(results)
    print(context)
