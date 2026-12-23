"""Hybrid Search (Dense FAISS BGE + BM25 Sparse) + RRF + Chinese-Native BGE Cross-Encoder Reranking."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .knowledge_base import KnowledgeDoc, get_knowledge_documents


def _bilingual_tokenize(text: str) -> List[str]:
    text_low = text.lower()
    en_tokens = re.findall(r"[a-z0-9_]+", text_low)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text_low)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


@dataclass
class RetrievedChunk:
    doc: KnowledgeDoc
    bm25_score: float
    dense_score: float
    rrf_score: float
    rerank_score: float


class HybridRAGRetriever:
    """Two-stage Hybrid Retriever:
    Stage 1: Dense FAISS (BAAI/bge-small-zh-v1.5) + BM25Okapi -> Reciprocal Rank Fusion
    Stage 2: Chinese-Native Cross-Encoder Reranking (BAAI/bge-reranker-base) calibrated with RRF & tags.
    """

    def __init__(
        self,
        docs: List[KnowledgeDoc] | None = None,
        use_neural_models: bool = True,
        dense_model_name: str = "BAAI/bge-small-zh-v1.5",
        rerank_model_name: str = "BAAI/bge-reranker-base",
    ):
        self.docs = docs or get_knowledge_documents()
        self.doc_texts = [
            f"{d.title}\n标签: {' '.join(d.tags)}\n{d.content}" for d in self.docs
        ]

        self.tokenized_corpus = [_bilingual_tokenize(t) for t in self.doc_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        self.encoder = None
        self.reranker = None
        self.backend_mode = "tfidf_svd_faiss"

        if use_neural_models:
            try:
                from sentence_transformers import CrossEncoder, SentenceTransformer

                self.encoder = SentenceTransformer(dense_model_name)
                emb = self.encoder.encode(
                    self.doc_texts, normalize_embeddings=True, show_progress_bar=False
                ).astype(np.float32)
                self.faiss_index = faiss.IndexFlatIP(emb.shape[1])
                self.faiss_index.add(emb)
                self.backend_mode = f"neural_faiss({dense_model_name})"

                try:
                    self.reranker = CrossEncoder(rerank_model_name)
                    self.backend_mode += f"+cross_encoder({rerank_model_name})"
                except Exception:
                    self.reranker = None
            except Exception:
                self.encoder = None
                self.reranker = None

        if self.encoder is None:
            self._tfidf = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), min_df=1, max_features=4096
            )
            X_tf = self._tfidf.fit_transform(self.doc_texts)
            n_comp = min(24, X_tf.shape[0] - 1, X_tf.shape[1] - 1)
            self._svd = TruncatedSVD(n_components=max(n_comp, 4), random_state=42)
            emb = self._svd.fit_transform(X_tf).astype(np.float32)
            emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
            self.faiss_index = faiss.IndexFlatIP(emb.shape[1])
            self.faiss_index.add(emb)

    def _encode_query(self, query: str) -> np.ndarray:
        if self.encoder is not None:
            return self.encoder.encode(
                [query], normalize_embeddings=True, show_progress_bar=False
            ).astype(np.float32)
        q_tf = self._tfidf.transform([query])
        vec = self._svd.transform(q_tf).astype(np.float32)
        return vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)

    def _entity_tag_score(self, query: str, doc: KnowledgeDoc) -> float:
        q_low = query.lower()
        q_toks = set(_bilingual_tokenize(query))
        d_toks = set(_bilingual_tokenize(f"{doc.title} {' '.join(doc.tags)} {doc.content}"))
        overlap = len(q_toks & d_toks) / max(len(q_toks), 1)
        tag_hits = sum(1.0 for tag in doc.tags if tag.lower() in q_low)
        type_boost = 0.22 if doc.doc_type in ("metric_glossary", "governance_rule") else 0.0
        return float(0.45 * overlap + 0.35 * min(tag_hits, 3) / 3.0 + type_boost)

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        candidate_k: int = 16,
        use_rerank: bool = True,
        mode: str = "hybrid",
    ) -> List[RetrievedChunk]:
        n_docs = len(self.docs)
        cand_k = min(candidate_k, n_docs)

        q_toks = _bilingual_tokenize(query)
        bm25_scores = np.asarray(self.bm25.get_scores(q_toks), dtype=float)
        bm25_rank_pos = {int(idx): r + 1 for r, idx in enumerate(np.argsort(-bm25_scores))}

        q_vec = self._encode_query(query)
        d_scores_raw, d_indices = self.faiss_index.search(q_vec, n_docs)
        dense_scores = np.zeros(n_docs, dtype=float)
        dense_rank_pos = {}
        for r, (idx, sc) in enumerate(zip(d_indices[0], d_scores_raw[0])):
            dense_scores[int(idx)] = float(sc)
            dense_rank_pos[int(idx)] = r + 1

        rrf_scores = np.zeros(n_docs, dtype=float)
        for i in range(n_docs):
            if mode == "dense_only":
                rrf_scores[i] = 1.0 / (60.0 + dense_rank_pos[i])
            elif mode == "bm25_only":
                rrf_scores[i] = 1.0 / (60.0 + bm25_rank_pos[i])
            else:
                rrf_scores[i] = 0.52 / (60.0 + dense_rank_pos[i]) + 0.48 / (60.0 + bm25_rank_pos[i])

        cand_indices = np.argsort(-rrf_scores)[:cand_k].tolist()

        if use_rerank:
            rrf_c = np.array([rrf_scores[i] for i in cand_indices], dtype=float)
            rrf_norm = (rrf_c - rrf_c.min()) / max(rrf_c.max() - rrf_c.min(), 1e-9)
            ent_c = np.array([self._entity_tag_score(query, self.docs[i]) for i in cand_indices], dtype=float)
            if self.reranker is not None:
                pairs = [(query, self.doc_texts[i]) for i in cand_indices]
                ce_raw = np.asarray(self.reranker.predict(pairs), dtype=float)
                ce_norm = (ce_raw - ce_raw.min()) / max(ce_raw.max() - ce_raw.min(), 1e-9)
                rerank_scores = (0.55 * ce_norm + 0.25 * rrf_norm + 0.20 * ent_c).tolist()
            else:
                rerank_scores = (0.50 * rrf_norm + 0.50 * ent_c).tolist()
            ranked = sorted(zip(cand_indices, rerank_scores), key=lambda x: x[1], reverse=True)[:top_k]
        else:
            ranked = [(i, float(rrf_scores[i])) for i in cand_indices[:top_k]]

        return [
            RetrievedChunk(
                doc=self.docs[idx],
                bm25_score=round(float(bm25_scores[idx]), 4),
                dense_score=round(float(dense_scores[idx]), 4),
                rrf_score=round(float(rrf_scores[idx]), 5),
                rerank_score=round(float(rr), 4),
            )
            for idx, rr in ranked
        ]

    def format_context(self, chunks: List[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[{r}] ({c.doc.doc_id} | {c.doc.doc_type} | score={c.rerank_score:.3f}) {c.doc.title}\n{c.doc.content}"
            for r, c in enumerate(chunks, 1)
        )
