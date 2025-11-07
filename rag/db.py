import chromadb
from chromadb.config import Settings
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import List, Tuple


class Database:
    def __init__(self, collection_name: str = "knowledge_base",
                 persist_directory: str = "./chroma_db",
                 model_cache_dir: str = './models'):

        Path(model_cache_dir).mkdir(parents=True, exist_ok=True)
        os.environ['SENTENCE_TRANSFORMERS_HOME'] = model_cache_dir

        self.embedding_model = SentenceTransformer(
            'sentence-transformers/all-MiniLM-L6-v2',
            cache_folder=model_cache_dir
        )

        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False
            )
        )

        self.collection = self.client.get_collection(name=collection_name)

    def search(self, query: str, top_k: int = 3) -> Tuple[List[str], List[float]]:
        query_embedding = self.embedding_model.encode(
            query,
            convert_to_numpy=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        documents = results['documents'][0] if results['documents'] else []
        distances = results['distances'][0] if results['distances'] else []

        return documents, distances

    def get_collection_size(self) -> int:
        return self.collection.count()
