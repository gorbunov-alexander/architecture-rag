import os
from rag.db import Database
from rag.client import YandexGPTClient
from rag.bot import Bot


def initialize():
    print("Инициализация базы данных...")
    db = Database(
        collection_name="knowledge_base",
        persist_directory="./chroma_db"
    )

    print(f"Количество документов: {db.get_collection_size()}")

    api_key = os.environ.get("YANDEX_API_KEY", "")
    folder_id = os.environ.get("YANDEX_FOLDER_ID", "")

    llm_client = YandexGPTClient(
        api_key=api_key,
        folder_id=folder_id,
        model="yandexgpt-lite"
    )

    rag_bot = Bot(
        db=db,
        llm_client=llm_client,
        top_k=3
    )

    return rag_bot


def main():
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'

    rag_bot = initialize()

    demo_queries = [
        "What is the name of Thorans's mother?",
        "Where it was created Mjornak?"
    ]

    print("\nВыполню несколько демо-запросов:\n")
    for query in demo_queries:
        result = rag_bot.query(query)
        print(f" Вопрос: {query}")
        print(f"\n{'='*60}")
        print(" Ответ:")
        print(f"{'='*60}")
        print(result['answer'])
        print(f"{'='*60}\n")
    # Запуск интерактивного режима
    print("\n\n ПЕРЕХОД В ИНТЕРАКТИВНЫЙ РЕЖИМ")
    rag_bot.chat()


if __name__ == "__main__":
    main()
