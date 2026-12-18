from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from app import memory
from app.models import Memory

class Result:
    def __init__(self,row): self.row=row
    def scalar_one_or_none(self): return self.row

@pytest.mark.asyncio
async def test_save_memory_creates_and_indexes(monkeypatch):
    db=SimpleNamespace(execute=AsyncMock(return_value=Result(None)),add=lambda x:None,commit=AsyncMock(),refresh=AsyncMock())
    monkeypatch.setattr(memory,'_index_memory',AsyncMock())
    row=await memory.save_memory(db,'alice','os_preference','Linux')
    assert row.user_id=='alice' and row.value=='Linux' and row.version==1
    db.commit.assert_awaited_once(); memory._index_memory.assert_awaited_once_with(row)

@pytest.mark.asyncio
async def test_save_memory_updates_version(monkeypatch):
    row=Memory(user_id='alice',memory_key='os_preference',value='Windows',version=1,deleted=False)
    db=SimpleNamespace(execute=AsyncMock(return_value=Result(row)),add=lambda x:None,commit=AsyncMock(),refresh=AsyncMock())
    monkeypatch.setattr(memory,'_index_memory',AsyncMock())
    saved=await memory.save_memory(db,'alice','os_preference','Linux')
    assert saved.version==2 and saved.value=='Linux' and not saved.deleted

@pytest.mark.asyncio
async def test_delete_memory_tombstones_row(monkeypatch):
    row=Memory(user_id='alice',memory_key='os_preference',value='Linux',version=1,deleted=False)
    db=SimpleNamespace(execute=AsyncMock(return_value=Result(row)),commit=AsyncMock())
    monkeypatch.setattr(memory,'get_qdrant_client',lambda: (_ for _ in ()).throw(RuntimeError('offline')))
    assert await memory.delete_memory(db,'alice','os_preference') is True
    assert row.deleted is True and row.version==2
    db.commit.assert_awaited_once()

@pytest.mark.asyncio
async def test_deleted_memory_not_found():
    db=SimpleNamespace(execute=AsyncMock(return_value=Result(None)))
    assert await memory.delete_memory(db,'alice','missing') is False

def test_memory_rejects_credentials():
    with pytest.raises(ValueError):
        memory.validate_memory_value('api_key=sk-this-is-a-long-secret-token')
    assert memory.validate_memory_value('Предпочитает инструкции для Linux')
