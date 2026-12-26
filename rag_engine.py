from collections import Counter, defaultdict
import os
import time
import uuid
from typing import Any, Dict, List

import requests
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


class AcademicHybridRAG:
    def __init__(self, persist_path: str = "./qdrant_db"):
        self.client = QdrantClient(path=persist_path)
        self.collection_name = "research_papers"
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.vector_size = self.embedder.get_embedding_dimension()
        self.documents: List[Dict[str, Any]] = []
        self.bm25 = None
        self._init_collection()
        self._load_index()

    def _init_collection(self) -> None:
        names = [collection.name for collection in self.client.get_collections().collections]
        if self.collection_name not in names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

    def _load_index(self) -> None:
        documents = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name, limit=512, offset=offset,
                with_payload=True, with_vectors=False,
            )
            documents.extend(point.payload for point in points if point.payload)
            if offset is None:
                break
        self.documents = documents
        self._build_bm25()

    def document_counts(self):
        return Counter(doc["source"] for doc in self.documents)

    def delete_sources(self, names):
        selected = set(names)
        ids = [doc["id"] for doc in self.documents if doc["source"] in selected]
        if ids:
            try:
                self.client.delete(collection_name=self.collection_name,
                                   points_selector=ids, wait=True)
            finally:
                self._load_index()
        return len(ids)

    def _check_duplicate(self, name, chunks):
        # Compare indexed passages so older uploads and renamed copies also match.
        by_source = defaultdict(set)
        for doc in self.documents:
            by_source[doc["source"]].add((doc["page"], doc["text"]))
        incoming = {(doc["page"], doc["text"]) for doc in chunks}
        for source, passages in by_source.items():
            if incoming == passages:
                raise ValueError(f"Already indexed as {source}. No chunks added.")
        if name in by_source:
            raise ValueError("Filename already in use. Rename the PDF or remove the old version first.")

    def _build_bm25(self) -> None:
        if not self.documents:
            self.bm25 = None
            return
        tokenized_corpus = [document["text"].lower().split() for document in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def ingest_pdf(
        self,
        pdf_path: str,
        source_name: str,
        chunk_size: int = 350,
        overlap: int = 50,
    ) -> int:
        if chunk_size <= overlap:
            raise ValueError("chunk_size must be greater than overlap")

        reader = PdfReader(pdf_path)
        chunks: List[Dict[str, Any]] = []

        for page_number, page in enumerate(reader.pages, start=1):
            words = (page.extract_text() or "").split()
            step = chunk_size - overlap
            for start in range(0, len(words), step):
                text = " ".join(words[start:start + chunk_size]).strip()
                if len(text) > 80:
                    chunks.append(
                        {
                            "id": str(uuid.uuid4()),
                            "text": text,
                            "source": source_name,
                            "page": page_number,
                        }
                    )

        if not chunks:
            return 0

        self._check_duplicate(source_name, chunks)
        embeddings = self.embedder.encode(
            [chunk["text"] for chunk in chunks],
            show_progress_bar=False,
        ).tolist()
        points = [
            PointStruct(id=chunk["id"], vector=embedding, payload=chunk)
            for chunk, embedding in zip(chunks, embeddings)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

        self.documents.extend(chunks)
        self._build_bm25()
        return len(chunks)

    def hybrid_retrieve(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        if not self.documents or self.bm25 is None:
            return []

        query_vector = self.embedder.encode(query, show_progress_bar=False).tolist()

        try:
            dense_response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k * 3,
                with_payload=True,
            )
            dense_hits = dense_response.points
        except AttributeError:
            dense_hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k * 3,
            )

        dense_ranks = {
            hit.payload["id"]: rank + 1
            for rank, hit in enumerate(dense_hits)
            if hit.payload
        }
        document_map = {
            hit.payload["id"]: dict(hit.payload)
            for hit in dense_hits
            if hit.payload
        }

        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda index: bm25_scores[index],
            reverse=True,
        )[:top_k * 3]
        bm25_ranks: Dict[str, int] = {}
        for rank, index in enumerate(bm25_indices):
            document = self.documents[index]
            bm25_ranks[document["id"]] = rank + 1
            document_map[document["id"]] = document

        rrf_scores: Dict[str, float] = {}
        for document_id in document_map:
            score = 0.0
            if document_id in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[document_id])
            if document_id in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[document_id])
            rrf_scores[document_id] = score

        fused_ids = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=True,
        )[:top_k * 2]
        candidates = [dict(document_map[document_id]) for document_id in fused_ids]

        rerank_scores = self.reranker.predict(
            [(query, candidate["text"]) for candidate in candidates]
        )
        for candidate, score in zip(candidates, rerank_scores):
            candidate["rerank_score"] = float(score)

        candidates.sort(key=lambda candidate: candidate["rerank_score"], reverse=True)
        return candidates[:top_k]


def verify_citation_semantic_scholar(
    query: str,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    parameters = {
        "query": query,
        "limit": limit,
        "fields": "title,authors,year,venue,citationCount,url",
    }
    headers = {"User-Agent": "advanced-rag-chatbot/1.0"}

    key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    if key:
        headers["x-api-key"] = key

    try:
        for attempt in range(3):
            response = requests.get(url, params=parameters, headers=headers, timeout=8)
            if response.status_code != 429:
                response.raise_for_status()
                papers = response.json().get("data")
                if not isinstance(papers, list):
                    return [{"error": "Unexpected search response."}]
                return [p for p in papers if isinstance(p, dict) and p.get("title")]

            # Avoid blocking the chat when the server asks for a long wait.
            wait = response.headers.get("Retry-After")
            delay = 2 ** (attempt + 1)
            if wait is not None:
                if not wait.isdecimal() or int(wait) > 8:
                    break
                delay = max(delay, int(wait))
            if attempt < 2:
                time.sleep(delay)
        return [{"error": "Rate limit reached (429). Try again later."}]
    except requests.HTTPError as exc:
        return [{"error": f"Search failed (HTTP {exc.response.status_code})."}]
    except (requests.RequestException, ValueError, AttributeError):
        return [{"error": "Could not retrieve search results. Try again later."}]
