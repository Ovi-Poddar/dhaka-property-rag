"""OpenAI embeddings with a reusable local index for the public corpus."""

import hashlib
import json
from threading import Lock
from urllib.request import Request, urlopen

import numpy as np


EMBEDDING_MODELS = ("text-embedding-3-small", "text-embedding-3-large")
BATCH_SIZE = 32


def unit_vectors(values, rows):
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != rows or vectors.shape[1] == 0:
        raise ValueError("OpenAI embeddings have an unexpected shape.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("OpenAI embeddings contain invalid values.")
    return vectors / norms


class OpenAIEmbeddingIndex:
    def __init__(self, documents, model, key, cache_directory, source_ids):
        try:
            import lancedb
        except ImportError as error:
            raise ValueError("Install requirements-openai.txt to use LanceDB and OpenAI embeddings.") from error
        self.documents = documents
        self.source_ids = source_ids
        self.model = model
        self.key = key
        fingerprint = json.dumps([model, source_ids, documents], ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(fingerprint).hexdigest()
        self.database = lancedb.connect(str(cache_directory))
        self.table_name = f"corpus_{digest}"
        self.lock = Lock()
        self.table = None

    def embed(self, documents):
        body = {"model": self.model, "input": documents, "encoding_format": "float"}
        request = Request("https://api.openai.com/v1/embeddings", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", f"Bearer {self.key}")
        with urlopen(request, timeout=30) as response:
            data = json.load(response)
        rows = sorted(data["data"], key=lambda item: item["index"])
        if [item["index"] for item in rows] != list(range(len(documents))):
            raise ValueError("OpenAI embeddings returned missing or duplicate inputs.")
        tokens = (data.get("usage") or {}).get("prompt_tokens")
        return unit_vectors([item["embedding"] for item in rows], len(documents)), tokens

    def load_corpus(self):
        with self.lock:
            if self.table is not None:
                return self.table, 0, True
            if self.table_name in self.database:
                table = self.database.open_table(self.table_name)
                if table.count_rows() != len(self.documents):
                    raise ValueError("Stored LanceDB table does not match the corpus size.")
                self.table = table
                return self.table, 0, True

            batches = []
            token_counts = []
            for start in range(0, len(self.documents), BATCH_SIZE):
                batch, tokens = self.embed(self.documents[start:start + BATCH_SIZE])
                batches.append(batch)
                token_counts.append(tokens)
            vectors = np.vstack(batches)
            rows = [{"chunk_index": index, "source_id": self.source_ids[index], "vector": vector.tolist()}
                    for index, vector in enumerate(vectors)]
            self.table = self.database.create_table(self.table_name, rows, exist_ok=True)
            tokens = sum(token_counts) if all(count is not None for count in token_counts) else None
            return self.table, tokens, False

    def rank(self, query, limit):
        table, indexed_tokens, cache_hit = self.load_corpus()
        query_vectors, query_tokens = self.embed([query])
        if query_vectors.shape[1] != table.schema.field("vector").type.list_size:
            raise ValueError("OpenAI query and corpus vectors have different dimensions.")
        hits = (table.search(query_vectors[0]).distance_type("cosine").select(["chunk_index", "_distance"])
                .limit(limit).to_list())
        return [hit["chunk_index"] for hit in hits], {
            "embedding_query_tokens": query_tokens, "embedding_index_tokens": indexed_tokens,
            "embedding_index_cache_hit": cache_hit,
        }
