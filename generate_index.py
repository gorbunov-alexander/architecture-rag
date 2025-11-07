import os
import json
from datetime import datetime
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions

DATA_DIR = "knowledge_base/"
INDEX_DIR = "chroma_db"
MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_CACHE_DIR = "models"

embedding_model = SentenceTransformer(MODEL_NAME)


def load_documents(data_dir):
    docs = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".txt"):
            file_path = os.path.join(data_dir, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                docs.append({
                    "content": content,
                    "source": file_path,
                    "title": os.path.splitext(filename)[0]
                })
    return docs


def chunk_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=lambda x: len(x.split()),
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""]
    )
    chunks = []
    chunk_id = 0
    for doc in docs:
        split_texts = text_splitter.split_text(doc["content"])
        for text in split_texts:
            chunks.append({
                "id": f"chunk_{chunk_id}",
                "document": text,
                "metadata": {
                    "source": doc["source"],
                    "title": doc["title"],
                    "chunk_id": chunk_id
                }
            })
            chunk_id += 1
    return chunks


def build_index(chunks, persist_dir=INDEX_DIR):
    chroma_client = chromadb.PersistentClient(path=persist_dir)

    Path(MODEL_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    os.environ['SENTENCE_TRANSFORMERS_HOME'] = MODEL_CACHE_DIR

    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)

    collection = chroma_client.get_or_create_collection(
        name="knowledge_base",
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["document"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks]
    )

    print(f"Индекс построен: {len(chunks)} чанков добавлено в {persist_dir}")
    return collection


if __name__ == "__main__":
    start = datetime.now()
    print("Загрузка документов...")
    documents = load_documents(DATA_DIR)
    print(f"Время обработки: {datetime.now() - start}")
    step = datetime.now()

    print("Разбиение на чанки...")
    chunks = chunk_documents(documents)
    print(f"Время обработки: {datetime.now() - step}")
    step = datetime.now()

    print("Построение индекса...")
    collection = build_index(chunks)
    print(f"Время обработки: {datetime.now() - step}")

    with open("chunks_metadata.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Время создания индекса: {datetime.now() - start}")
