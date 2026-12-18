from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from fastapi import HTTPException
from app.auth import get_current_user

class Result:
    def __init__(self,row): self.row=row
    def scalar_one_or_none(self): return self.row

@pytest.mark.asyncio
async def test_missing_bearer_token_is_rejected():
    with pytest.raises(HTTPException) as e:
        await get_current_user(None, None)
    assert e.value.status_code==401

@pytest.mark.asyncio
async def test_invalid_token_is_rejected():
    db=SimpleNamespace(execute=AsyncMock(return_value=Result(None)))
    with pytest.raises(HTTPException) as e:
        await get_current_user('Bearer invalid',db)
    assert e.value.status_code==401

@pytest.mark.asyncio
async def test_valid_token_returns_identity():
    user=SimpleNamespace(user_id='alice',tenant_id='aurora',role='user')
    db=SimpleNamespace(execute=AsyncMock(return_value=Result(user)))
    assert await get_current_user('Bearer token',db) is user
