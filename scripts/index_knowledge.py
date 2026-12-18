import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.database import AsyncSessionLocal
from app.rag import rebuild_knowledge_index


async def main():
    async with AsyncSessionLocal() as db:
        result = await rebuild_knowledge_index(db)

    print("Knowledge index created successfully")
    print(f"Documents indexed: {result['documents']}")
    print(f"Chunks indexed: {result['chunks']}")


if __name__ == "__main__":
    asyncio.run(main())
