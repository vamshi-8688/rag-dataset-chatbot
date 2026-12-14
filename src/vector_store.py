import faiss
import numpy as np


class FaissVectorStore:
    """FAISS inner-product index over L2-normalized vectors (cosine similarity)."""

    def __init__(self, dimension: int):
        self.index = faiss.IndexFlatIP(dimension)

    def add(self, vectors: np.ndarray):
        vectors = np.asarray(vectors, dtype="float32")
        if vectors.ndim != 2:
            raise ValueError("Vectors must be a 2D array.")
        self.index.add(vectors)

    def search(self, query_vector: np.ndarray, top_k: int = 3):
        query_vector = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        k = min(max(1, int(top_k)), self.index.ntotal)
        scores, indices = self.index.search(query_vector, k)
        return scores[0].tolist(), indices[0].tolist()
