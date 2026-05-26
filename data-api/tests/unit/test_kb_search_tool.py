import os
import sys

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
os.environ.setdefault("BUCKET_NAME", "test-bucket")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from unittest.mock import AsyncMock, MagicMock
import pytest


def test_format_results_extracts_parent_text():
    from app.core.agents.tools.kb_search_tool import _format_results

    results = [
        {
            "success": True,
            "data": {
                "results": [
                    {"parent_text": "ICAO Annex 13 điều khoản 1"},
                    {"parent_text": "VNA SOP chapter 2"},
                ]
            },
        }
    ]
    output = _format_results(results)
    assert "ICAO Annex 13 điều khoản 1" in output
    assert "VNA SOP chapter 2" in output


def test_format_results_falls_back_to_content():
    from app.core.agents.tools.kb_search_tool import _format_results

    results = [
        {
            "success": True,
            "data": {"results": [{"content": "fallback content"}]},
        }
    ]
    output = _format_results(results)
    assert "fallback content" in output


def test_format_results_graph_context():
    from app.core.agents.tools.kb_search_tool import _format_results

    results = [{"success": True, "data": {"context": "graph rag context"}}]
    output = _format_results(results)
    assert "graph rag context" in output


def test_format_results_skips_failed():
    from app.core.agents.tools.kb_search_tool import _format_results

    results = [{"success": False, "data": {"results": [{"parent_text": "should be skipped"}]}}]
    output = _format_results(results)
    assert output == "Không tìm thấy thông tin liên quan."


async def test_kb_search_tool_calls_data_api_with_state_kb_ids():
    from app.core.agents.tools.kb_search_tool import make_kb_search_tool

    mock_client = MagicMock()
    mock_client.batch_query_knowledge_bases = AsyncMock(
        return_value=[
            {"success": True, "data": {"results": [{"parent_text": "relevant doc"}]}}
        ]
    )

    tool = make_kb_search_tool(mock_client)

    state = {
        "messages": [],
        "kb_ids": ["kb-abc", "kb-xyz"],
        "agent_id": "",
        "user_id": "",
        "guardrail_passed": True,
        "context": None,
    }

    result = await tool.ainvoke({
        "query": "ICAO Annex 13 quy định về điều tra tai nạn hàng không",
        "state": state,
    })

    mock_client.batch_query_knowledge_bases.assert_called_once_with(
        kb_ids=["kb-abc", "kb-xyz"],
        query_text="ICAO Annex 13 quy định về điều tra tai nạn hàng không",
        top_k=10,
    )
    assert "relevant doc" in result


def test_format_results_empty_list():
    from app.core.agents.tools.kb_search_tool import _format_results

    assert _format_results([]) == "Không tìm thấy thông tin liên quan."


def test_get_tools_returns_one_tool():
    from app.core.agents.tools.registry import get_tools

    mock_client = MagicMock()
    tools = get_tools(mock_client)
    assert len(tools) == 1
    assert tools[0].name == "kb_search"
