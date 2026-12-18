
import pytest

from app.tools import TOOL_DEFINITIONS, execute_tool


@pytest.mark.asyncio
async def test_unknown_tool():
    result = await execute_tool(
        "unknown_tool",
        {},
        db=None,
        user=None,
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "UNKNOWN_TOOL"


@pytest.mark.asyncio
async def test_invalid_tool_arguments():
    result = await execute_tool(
        "get_service_status",
        {"service_id": "unknown"},
        db=None,
        user=None,
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_model_cannot_override_tenant():
    result = await execute_tool(
        "get_account",
        {"tenant_id": "borealis"},
        db=None,
        user=None,
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "VALIDATION_ERROR"


def test_all_required_tools_are_registered():
    tool_names = {
        item["function"]["name"]
        for item in TOOL_DEFINITIONS
    }

    expected = {
        "search_knowledge",
        "get_account",
        "get_service_status",
        "get_ticket",
        "create_ticket",
        "prepare_ticket_proposal",
        "save_memory",
        "update_memory",
        "delete_memory",
    }

    assert expected.issubset(tool_names)


def test_prepare_ticket_schema_rejects_tenant_override():
    from app.tools import TOOL_HANDLERS
    schema, _ = TOOL_HANDLERS["prepare_ticket_proposal"]
    result = schema.model_validate({
        "session_id": "s1", "subject": "Upload issue",
        "description": "Cannot upload a large file",
        "service_id": "upload", "priority": "P2",
    })
    assert result.session_id == "s1"
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        schema.model_validate({
            "session_id": "s1", "subject": "Upload issue",
            "description": "Cannot upload a large file",
            "service_id": "upload", "priority": "P2",
            "tenant_id": "borealis",
        })

@pytest.mark.asyncio
async def test_ticket_creation_requires_confirmed_proposal(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from app.tools import TOOL_HANDLERS
    proposal = SimpleNamespace(
        proposal_id='proposal-1', user_id='alice', confirmed=False,
        ticket_id=None, subject='Issue', description='Upload failed',
        service_id='upload', priority='P2',
    )
    class Result:
        def scalar_one_or_none(self): return proposal
    db = SimpleNamespace(execute=AsyncMock(return_value=Result()))
    upstream = AsyncMock()
    monkeypatch.setattr('app.tools._nimbus_request', upstream)
    result = await execute_tool(
        'create_ticket',
        {'proposal_id':'proposal-1','idempotency_key':'test-key-0001'},
        db=db,
        user=SimpleNamespace(user_id='alice', tenant_id='aurora', role='user'),
    )
    assert result['ok'] is False
    assert result['error']['code'] == 'CONFIRMATION_REQUIRED'
    upstream.assert_not_awaited()

@pytest.mark.asyncio
async def test_editing_uncreated_proposal_invalidates_confirmation():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from app.tools import PrepareTicketProposalArgs, tool_prepare_ticket_proposal
    old = SimpleNamespace(
        proposal_id='p1', user_id='alice', session_id='s1',
        subject='Old subject', description='Old description',
        service_id='upload', priority='P2', revision='a'*64,
        confirmed=True, ticket_id=None,
    )
    class Result:
        def scalar_one_or_none(self): return old
    db = SimpleNamespace(execute=AsyncMock(return_value=Result()), commit=AsyncMock(), refresh=AsyncMock())
    result = await tool_prepare_ticket_proposal(
        PrepareTicketProposalArgs(
            session_id='s1', subject='New subject',
            description='New description for the same issue',
            service_id='upload', priority='P2',
        ), db,
        SimpleNamespace(user_id='alice', tenant_id='aurora'),
    )
    assert result['proposal_id'] == 'p1'
    assert old.subject == 'New subject'
    assert old.confirmed is False
    assert old.revision != 'a'*64
