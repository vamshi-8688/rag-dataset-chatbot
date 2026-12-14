import os
from src.data_loader import load_dataset
from src.preprocessing import prepare_documents
from src.embeddings import load_embedding_model, encode_texts
from src.vector_store import FaissVectorStore
from src.retriever import Retriever
from src.llm import generate_answer, FALLBACK


class RAGChatbot:
    def __init__(self, dataset_path: str):
        df = load_dataset(dataset_path)
        self.documents, self.metadata = prepare_documents(df)

        self.embedding_model = load_embedding_model()
        document_vectors = encode_texts(self.embedding_model, self.documents)

        self.vector_store = FaissVectorStore(document_vectors.shape[1])
        self.vector_store.add(document_vectors)

        self.retriever = Retriever(
            self.embedding_model,
            self.vector_store,
            self.documents,
            self.metadata,
        )
        self.top_k = int(os.getenv("TOP_K", "3"))
        self.threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))

    def ask(self, question: str):
        question = question.strip()
        if not question:
            return {
                "answer": "Please enter a question.",
                "sources": [],
                "accepted": False,
            }

        results = self.retriever.retrieve(question, self.top_k)
        relevant = [item for item in results if item.score >= self.threshold]

        if not relevant:
            return {
                "answer": FALLBACK,
                "sources": results,
                "accepted": False,
            }

        answer = generate_answer(question, relevant)
        return {
            "answer": answer,
            "sources": relevant,
            "accepted": True,
        }
