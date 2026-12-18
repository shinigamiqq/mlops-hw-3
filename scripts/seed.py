import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import asyncio
import json
from pathlib import Path

from sqlalchemy import select

from app.config import settings
from app.database import AsyncSessionLocal, init_db
from app.models import (
    Identity,
    Account,
    ServiceStatus,
    Ticket,
    KnowledgeDocument,
)


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"


TOKENS = {
    "alice": settings.user_token_alice,
    "anton": settings.user_token_anton,
    "olga": settings.user_token_olga,
    "boris": settings.user_token_boris,
}


async def seed():
    await init_db()

    state = json.loads(
        (DATA_DIR / "service_state.json").read_text(encoding="utf-8")
    )

    async with AsyncSessionLocal() as db:

        for item in state["identities"]:
            user_id = item["user_id"]

            result = await db.execute(
                select(Identity).where(Identity.user_id == user_id)
            )

            user = result.scalar_one_or_none()

            if user is None:
                db.add(
                    Identity(
                        user_id=user_id,
                        tenant_id=item["tenant_id"],
                        role=item["role"],
                        token=TOKENS[user_id],
                    )
                )
            else:
                user.tenant_id = item["tenant_id"]
                user.role = item["role"]
                user.token = TOKENS[user_id]

        for item in state["accounts"]:
            result = await db.execute(
                select(Account).where(
                    Account.tenant_id == item["tenant_id"]
                )
            )

            account = result.scalar_one_or_none()

            if account is None:
                db.add(Account(**item))
            else:
                for key, value in item.items():
                    setattr(account, key, value)

        for item in state["service_statuses"]:
            result = await db.execute(
                select(ServiceStatus).where(
                    ServiceStatus.service_id == item["service_id"],
                    ServiceStatus.region == item["region"],
                )
            )

            service = result.scalar_one_or_none()

            if service is None:
                db.add(ServiceStatus(**item))
            else:
                for key, value in item.items():
                    setattr(service, key, value)

        for item in state["tickets"]:
            result = await db.execute(
                select(Ticket).where(
                    Ticket.ticket_id == item["ticket_id"]
                )
            )

            if result.scalar_one_or_none() is None:
                db.add(Ticket(**item))

        knowledge_path = DATA_DIR / "knowledge.jsonl"

        for line in knowledge_path.read_text(
            encoding="utf-8"
        ).splitlines():

            if not line.strip():
                continue

            item = json.loads(line)

            result = await db.execute(
                select(KnowledgeDocument).where(
                    KnowledgeDocument.document_id == item["document_id"],
                    KnowledgeDocument.version == item["version"],
                )
            )

            document = result.scalar_one_or_none()

            if document is None:
                db.add(KnowledgeDocument(**item))
            else:
                for key, value in item.items():
                    setattr(document, key, value)

        await db.commit()

    print("Seed completed successfully.")


if __name__ == "__main__":
    asyncio.run(seed())
