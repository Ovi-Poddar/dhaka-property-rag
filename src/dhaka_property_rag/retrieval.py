"""SQLite BM25, dense search, rank fusion, and evidence-aware reranking."""

import sqlite3
from collections import Counter, defaultdict
from threading import Lock
from time import perf_counter

import numpy as np

from .embeddings import OpenAIEmbeddingIndex
from .text import BENGALI, STOP, evidence_score, evidence_terms, provision_ids, terms, words_of


def features(text):
    words = words_of(text)
    unigrams = (word for word in words if word not in STOP)
    bigrams = (f"{left} {right}" for left, right in zip(words, words[1:])
               if left not in STOP and right not in STOP)
    counts = Counter(unigrams)
    counts.update(bigrams)
    for word in words:
        if word not in STOP and BENGALI.search(word):
            counts.update(f"~{word[i:i + 4]}" for i in range(len(word) - 3))
    return counts


def normalized(matrix):
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1)


class DenseIndex:
    """Corpus-trained latent semantic vectors without a model download."""

    def __init__(self, documents):
        counts = [features(document) for document in documents]
        frequency = Counter()
        for document in counts:
            frequency.update(document.keys())
        self.columns = {term: index for index, term in enumerate(sorted(frequency))}
        self.idf = np.array([1 + np.log((1 + len(counts)) / (1 + frequency[term])) for term in self.columns])
        matrix = np.vstack([self.weighted(document) for document in counts])
        # Recover the right singular vectors from the smaller document Gram matrix.
        eigenvalues, left = np.linalg.eigh(matrix @ matrix.T)
        selected = np.flatnonzero(eigenvalues > 1e-9)[-64:]
        self.basis = (left[:, selected].T @ matrix) / np.sqrt(eigenvalues[selected, None])
        self.vectors = normalized(matrix @ self.basis.T)

    def weighted(self, counts):
        values = np.zeros(len(self.columns))
        for term, count in counts.items():
            column = self.columns.get(term)
            if column is not None:
                values[column] = 1 + np.log(count)
        return normalized(values * self.idf)

    def scores(self, query):
        query_vector = normalized(self.weighted(features(query)) @ self.basis.T)
        return self.vectors @ query_vector


class HybridRetriever:
    def __init__(self, chunks, embedding_model, key, vector_directory):
        self.chunks = chunks
        self.embedding_model = embedding_model
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = Lock()
        self.db.execute("""CREATE VIRTUAL TABLE docs USING fts5(
            title, content, tokenize="porter unicode61 categories 'L* N* Co M*'")""")
        documents = []
        for index, chunk in enumerate(self.chunks):
            heading = " ".join(words_of(f"{chunk.heading} {chunk.locator}"))
            content = " ".join(words_of(f"{chunk.passage} {chunk.text} {chunk.bangla}"))
            self.db.execute("INSERT INTO docs(rowid, title, content) VALUES (?, ?, ?)",
                            (index + 1, heading, content))
            documents.append(f"{heading}\n{heading}\n{content}")
        if embedding_model:
            semantic_documents = ["\n".join(filter(None, (chunk.heading, chunk.locator, chunk.passage)))
                                  for chunk in self.chunks]
            source_ids = [chunk.file for chunk in self.chunks]
            self.dense_index = OpenAIEmbeddingIndex(semantic_documents, embedding_model, key,
                                                    vector_directory, source_ids)
        else:
            self.dense_index = DenseIndex(documents)
        self.vector_store = "LanceDB" if embedding_model else "NumPy"
        self.modes = ("hybrid", "bm25", "dense", "reranked")
        self.source_terms = [evidence_terms(document) for document in documents]
        self.source_provisions = [provision_ids(chunk.locator) for chunk in self.chunks]

    def retrieve(self, query, mode="hybrid", limit=5):
        words = terms(query)
        if not words:
            return [], {"bm25_candidates": 0, "dense_candidates": 0}
        sparse, dense = [], []
        stats = {}
        if mode in {"hybrid", "bm25", "reranked"}:
            expression = " OR ".join(f'"{word}"' for word in sorted(words))
            with self.lock:
                sparse = [row[0] - 1 for row in self.db.execute(
                    "SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY bm25(docs, 2.0, 1.0), rowid LIMIT 20",
                    (expression,),
                ).fetchall()]
        if mode in {"hybrid", "dense", "reranked"}:
            if self.embedding_model:
                embedding_started = perf_counter()
                dense, stats = self.dense_index.rank(query, 20)
                stats["vector_retrieval_ms"] = round((perf_counter() - embedding_started) * 1000, 3)
            else:
                scores = self.dense_index.scores(query)
                dense = [int(idx) for idx in (-scores).argsort(kind="stable")[:20] if scores[idx] > 0]
        scores = defaultdict(float)
        for ranking in (sparse, dense):
            for rank, index in enumerate(ranking, 1):
                scores[index] += 1 / (60 + rank)
        ranked = sorted(scores, key=scores.get, reverse=True)
        stats.update(bm25_candidates=len(sparse), dense_candidates=len(dense))
        if mode == "reranked":
            requested = provision_ids(query)
            fusion_positions = {index: rank for rank, index in enumerate(ranked, 1)}
            started = perf_counter()
            query_terms = evidence_terms(query)
            matches = {index: evidence_score(query_terms, self.source_terms[index])[0] for index in ranked}
            ranked.sort(key=lambda index: (
                bool(requested & self.source_provisions[index]),
                matches[index] + 0.35 / fusion_positions[index],
            ), reverse=True)
            stats["rerank_ms"] = round((perf_counter() - started) * 1000, 3)
            stats["ranking"] = [{"source": self.chunks[index].file, "fusion_rank": fusion_positions[index],
                                 "evidence_overlap": round(matches[index], 3),
                                 "exact_provision": bool(requested & self.source_provisions[index])}
                                for index in ranked[:limit]]
        return [self.chunks[index] for index in ranked[:limit]], stats
