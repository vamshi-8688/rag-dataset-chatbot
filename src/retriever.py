from dataclasses import dataclass
from typing import Any
from src.embeddings import encode_texts


@dataclass
class RetrievedItem:
    text: str
    metadata: dict[str, Any]
    score: float


class Retriever:
    def __init__(self, model, vector_store, documents, metadata):
        self.model = model
        self.vector_store = vector_store
        self.documents = documents
        self.metadata = metadata

    def retrieve(self, question: str, top_k: int = 3):
        query_vector = encode_texts(self.model, [question])[0]
        scores, indices = self.vector_store.search(query_vector, top_k)
        results = []
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self.documents):
                continue
            results.append(RetrievedItem(
                text=self.documents[idx],
                metadata=self.metadata[idx],
                score=float(score),
            ))
        return results
