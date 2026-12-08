from prometheus_client import Counter, Gauge, Histogram

DOCS = Counter(
    "rag_ingest_documents_total", "Documents seen by ingestion", ["source", "result"]
)  # indexed|unchanged|deleted|error
CHUNKS = Counter("rag_ingest_chunks_total", "Chunks written", ["source"])
SYNC_SECONDS = Histogram(
    "rag_sync_duration_seconds",
    "One connector sync",
    ["source"],
    buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600),
)
LAST_SYNC = Gauge(
    "rag_last_sync_timestamp_seconds", "Unix time of last successful sync", ["source"]
)
INDEX_SIZE = Gauge("rag_index_points", "Chunks in the vector index")
RETRIEVE_SECONDS = Histogram(
    "rag_retrieve_seconds",
    "Retrieval stage latency",
    ["stage"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)
RETRIEVED = Histogram(
    "rag_hits_returned", "Hits returned per query", buckets=(0, 1, 2, 3, 4, 6, 8, 10)
)
QUERIES = Counter(
    "rag_queries_total", "Questions answered", ["endpoint", "grounded"]
)  # grounded = had hits
