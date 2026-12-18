
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import select

from app.database import AsyncSessionLocal
from app.models import Identity
from app.rag import search_knowledge


async def main():
    async with AsyncSessionLocal() as db:
        users = {}

        for user_id in ["alice", "boris", "olga"]:
            result = await db.execute(
                select(Identity).where(
                    Identity.user_id == user_id
                )
            )
            users[user_id] = result.scalar_one()

        query = "правило организации Aurora публичные ссылки"

        for user_id in ["alice", "boris", "olga"]:
            results = await search_knowledge(
                db,
                query,
                users[user_id],
                top_k=20,
            )

            document_ids = {
                item["document_id"] for item in results
            }

            print(f"\nПользователь: {user_id}")
            print("Найденные документы:", sorted(document_ids))

            if user_id == "alice":
                assert "aurora_rules" in document_ids

            if user_id == "boris":
                assert "aurora_rules" not in document_ids

        query = "внутренняя очередь эскалации Aurora AURORA-L2"

        alice_results = await search_knowledge(
            db, query, users["alice"], top_k=20
        )
        olga_results = await search_knowledge(
            db, query, users["olga"], top_k=20
        )

        alice_ids = {
            item["document_id"] for item in alice_results
        }
        olga_ids = {
            item["document_id"] for item in olga_results
        }

        assert "aurora_operator_note" not in alice_ids
        assert "aurora_operator_note" in olga_ids

        query = "максимальный размер файла на тарифе Team"

        results = await search_knowledge(
            db, query, users["alice"], top_k=20
        )

        versions = {
            (item["document_id"], item["version"])
            for item in results
        }

        assert ("upload_limits", 1) not in versions
        assert ("upload_limits", 2) in versions

        print("\nВсе проверки RAG пройдены успешно!")


if __name__ == "__main__":
    asyncio.run(main())
