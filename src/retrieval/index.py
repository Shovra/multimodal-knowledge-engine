from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from qdrant_client import QdrantClient, models

from src.retrieval.chunker import Chunk

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
SearchMode = Literal["dense", "hybrid"]


class HybridRetriever:
    def __init__(
        self,
        storage_path: Path | str = "data/qdrant_local",
        url: str | None = None,
    ) -> None:
        resolved_url = url if url is not None else os.getenv("QDRANT_URL")
        if resolved_url:
            self.client = QdrantClient(url=resolved_url)
        else:
            self.client = QdrantClient(path=str(storage_path))

    def close(self) -> None:
        self.client.close()

    def build_collection(
        self,
        collection_name: str,
        chunks: list[Chunk],
        batch_size: int = 32,
    ) -> int:
        if self.client.collection_exists(collection_name):
            self.client.delete_collection(collection_name)

        dense_size = self.client.get_embedding_size(DENSE_MODEL)
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_size,
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                ),
            },
        )

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            points = [
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        "dense": models.Document(
                            text=chunk.text,
                            model=DENSE_MODEL,
                        ),
                        "sparse": models.Document(
                            text=chunk.text,
                            model=SPARSE_MODEL,
                        ),
                    },
                    payload=chunk.model_dump(),
                )
                for chunk in batch
            ]
            self.client.upsert(collection_name=collection_name, points=points)

        return len(chunks)

    def search(
        self,
        collection_name: str,
        query: str,
        mode: SearchMode = "hybrid",
        top_k: int = 5,
    ) -> list[models.ScoredPoint]:
        if mode == "dense":
            result = self.client.query_points(
                collection_name=collection_name,
                query=models.Document(text=query, model=DENSE_MODEL),
                using="dense",
                limit=top_k,
            )
            return list(result.points)

        prefetch_limit = max(top_k * 4, 20)
        result = self.client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=models.Document(text=query, model=DENSE_MODEL),
                    using="dense",
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=models.Document(text=query, model=SPARSE_MODEL),
                    using="sparse",
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
        )
        return list(result.points)
