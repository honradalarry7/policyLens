"""Hybrid retrieval: BM25 + dense vectors (FAISS), reciprocal rank fusion, cross-encoder rerank."""

import hashlib
import json
import math
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import numpy as np

from .config import Settings
from .ingest import Chunk, chunk_pages, extract_pages

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. No model download; used for tests and CI."""

    dim = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
                out[row, h % self.dim] += 1.0 if (h >> 63) else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class STEmbedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]


class BM25:
    """Okapi BM25 over an inverted index (Lucene-style IDF, always non-negative)."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.lengths = [len(doc) for doc in corpus]
        self.avg_len = (sum(self.lengths) / len(corpus)) if corpus else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(corpus):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))
        n = len(corpus)
        self.idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()
        }

    def scores(self, query: list[str]) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for term in set(query):
            for i, tf in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.lengths[i] / self.avg_len
                out[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return out


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion of several ranked id lists."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] += 1.0 / (k + rank + 1)
    return fused


class HybridIndex:
    def __init__(self, settings: Settings, embedder=None, reranker=None):
        self.settings = settings
        if embedder is None:
            embedder = (
                HashEmbedder()
                if settings.embed_backend == "hash"
                else STEmbedder(settings.embed_model)
            )
        if reranker is None and settings.rerank_model and settings.embed_backend != "hash":
            reranker = CrossEncoderReranker(settings.rerank_model)
        self.embedder, self.reranker = embedder, reranker
        self.docs: dict[str, dict] = {}
        self.chunks: list[Chunk] = []
        self.emb = np.zeros((0, 0), dtype=np.float32)
        self._lock = threading.RLock()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self._load()
        self._rebuild()

    # ---------- persistence ----------
    @property
    def _store(self) -> Path:
        return self.settings.data_dir / "store.json"

    @property
    def _vectors(self) -> Path:
        return self.settings.data_dir / "vectors.npy"

    def _load(self) -> None:
        if self._store.exists() and self._vectors.exists():
            data = json.loads(self._store.read_text(encoding="utf-8"))
            self.docs = data["docs"]
            self.chunks = [Chunk(**c) for c in data["chunks"]]
            self.emb = np.load(self._vectors)

    def _save(self) -> None:
        payload = {"docs": self.docs, "chunks": [c.to_dict() for c in self.chunks]}
        self._store.write_text(json.dumps(payload), encoding="utf-8")
        np.save(self._vectors, self.emb)

    def _rebuild(self) -> None:
        self.bm25 = BM25([tokenize(c.context_text) for c in self.chunks])
        self.faiss = None
        if self.chunks:
            self.faiss = faiss.IndexFlatIP(self.emb.shape[1])  # cosine on normalized vectors
            self.faiss.add(self.emb)

    # ---------- documents ----------
    def add_document(self, path: Path, name: str | None = None) -> dict:
        name = name or path.name
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with self._lock:
            for doc in self.docs.values():
                if doc["sha256"] == sha:
                    return doc
            doc_id = sha[:12]
            pages = extract_pages(path)
            s = self.settings
            chunks = chunk_pages(doc_id, name, pages, s.chunk_words, s.chunk_overlap)
            if not chunks:
                raise ValueError("No extractable text found in document")
            vecs = self.embedder.encode([c.context_text for c in chunks])
            self.emb = vecs if not self.chunks else np.vstack([self.emb, vecs])
            self.chunks.extend(chunks)
            doc = {
                "id": doc_id,
                "name": name,
                "pages": len(pages),
                "chunks": len(chunks),
                "sections": list(dict.fromkeys(c.section for c in chunks if c.section)),
                "sha256": sha,
                "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self.docs[doc_id] = doc
            self._rebuild()
            self._save()
            return doc

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if doc_id not in self.docs:
                return False
            keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
            self.emb = self.emb[keep] if keep else np.zeros((0, 0), dtype=np.float32)
            self.chunks = [self.chunks[i] for i in keep]
            del self.docs[doc_id]
            self._rebuild()
            self._save()
            return True

    # ---------- search ----------
    def search(self, query: str, k: int = 5, doc_id: str | None = None) -> list[dict]:
        with self._lock:
            if not self.chunks or not query.strip():
                return []
            n = len(self.chunks)
            allowed = (lambda i: self.chunks[i].doc_id == doc_id) if doc_id else (lambda i: True)
            depth = n if doc_id else min(n, self.settings.candidates)

            lexical = self.bm25.scores(tokenize(query))
            lex_rank = [i for i in sorted(lexical, key=lexical.get, reverse=True) if allowed(i)]
            _, ids = self.faiss.search(self.embedder.encode([query]), depth)
            vec_rank = [int(i) for i in ids[0] if i >= 0 and allowed(int(i))]

            cap = self.settings.candidates
            fused = rrf([lex_rank[:cap], vec_rank[:cap]])
            order = sorted(fused, key=fused.get, reverse=True)[: max(k, 20)]
            scores = {i: fused[i] for i in order}
            if self.reranker and order:
                rerank = self.reranker.score(query, [self.chunks[i].text for i in order])
                scores = dict(zip(order, rerank))
                order = sorted(order, key=scores.get, reverse=True)
            return [
                {
                    **self.chunks[i].to_dict(),
                    "score": round(float(scores[i]), 4),
                    "matched": [m for m, r in (("bm25", lex_rank), ("vector", vec_rank)) if i in r[:cap]],
                }
                for i in order[:k]
            ]
