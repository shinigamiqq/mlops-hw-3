
from fastapi import Depends, HTTPException, Header
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models import Identity


async def get_current_user(
    authorization: str | None = Header(default=None),
    db: AsyncSession = Depends(get_db),
):
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Authorization header is required",
        )

    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Invalid authorization scheme",
        )

    token = authorization.removeprefix("Bearer ").strip()

    result = await db.execute(
        select(Identity).where(Identity.token == token)
    )

    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid token",
        )

    return user


async def require_operator(
    user: Identity = Depends(get_current_user),
):
    if user.role != "operator":
        raise HTTPException(
            status_code=403,
            detail="Operator permissions required",
        )

    return user
