"""Export application trace events as JSONL without credentials or message secrets."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sqlalchemy import select
from app.database import AsyncSessionLocal, init_db
from app.models import TraceEvent

async def export(path: Path, limit: int):
    await init_db()
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(TraceEvent).order_by(TraceEvent.created_at.desc()).limit(limit))
        rows = list(reversed(result.scalars().all()))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            try: details = json.loads(r.details or '{}')
            except Exception: details = {}
            f.write(json.dumps({
                'id': r.id, 'user_id': r.user_id, 'session_id': r.session_id,
                'request_id': r.request_id, 'event': r.event,
                'details': details, 'duration_ms': r.duration_ms,
                'created_at': r.created_at.isoformat() if r.created_at else None,
            }, ensure_ascii=False) + '\n')
    print(f'Exported {len(rows)} trace events to {path}')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output', default='reports/traces.jsonl'); p.add_argument('--limit', type=int, default=10000)
    a=p.parse_args(); asyncio.run(export(ROOT/a.output, a.limit))
