"""Rebuild Qdrant memory vectors from non-deleted PostgreSQL rows."""
import asyncio
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.database import AsyncSessionLocal, init_db
from app.memory import rebuild_memory_index
async def main():
    await init_db()
    async with AsyncSessionLocal() as db:
        count=await rebuild_memory_index(db)
    print(f'Rebuilt semantic memory index: {count} active memories')
if __name__=='__main__': asyncio.run(main())
