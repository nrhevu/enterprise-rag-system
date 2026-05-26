import os
import sys

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
os.environ.setdefault("BUCKET_NAME", "test-bucket")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from langchain_core.messages import AIMessage

from app.exceptions import GuardrailError


def _make_graph_mock(events=None, ainvoke_result=None):
    graph = MagicMock()

    async def fake_astream_events(state, config=None, version="v2"):
        for event in (events or []):
            yield event

    graph.astream_events = fake_astream_events
    graph.ainvoke = AsyncMock(
        return_value=ainvoke_result or {"messages": [AIMessage(content="ok")]}
    )
    return graph


async def test_stream_yields_tokens():
    with (
        patch("app.core.agents.agent.DataApiClient"),
        patch("app.core.agents.agent.GuardrailNode"),
        patch("app.core.agents.agent.build_chatbot_graph") as mock_build,
    ):
        events = [
            {
                "event": "on_chat_model_stream",
                "data": {"chunk": MagicMock(content="Theo ")},
            },
            {
                "event": "on_chat_model_stream",
                "data": {"chunk": MagicMock(content="ICAO...")},
            },
            {
                "event": "on_node_start",
                "data": {},
            },
        ]
        mock_build.return_value = _make_graph_mock(events=events)

        from app.core.agents.agent import ChatbotAgent

        agent = ChatbotAgent(model="gemini/gemini-2.0-flash", temperature=0.7)
        chunks = []
        async for chunk in agent.stream(message="Test", kb_ids=["kb1"]):
            chunks.append(chunk)

    assert chunks == ["Theo ", "ICAO..."]


async def test_stream_catches_guardrail_error():
    with (
        patch("app.core.agents.agent.DataApiClient"),
        patch("app.core.agents.agent.GuardrailNode"),
        patch("app.core.agents.agent.build_chatbot_graph") as mock_build,
    ):
        graph = MagicMock()

        async def raise_guardrail(state, config=None, version="v2"):
            raise GuardrailError("Input contains potentially harmful content", {})
            yield  # makes it an async generator

        graph.astream_events = raise_guardrail
        mock_build.return_value = graph

        from app.core.agents.agent import ChatbotAgent

        agent = ChatbotAgent()
        chunks = []
        async for chunk in agent.stream(message="bad input", kb_ids=[]):
            chunks.append(chunk)

    assert len(chunks) == 1
    assert "harmful" in chunks[0]


async def test_chat_returns_last_ai_message():
    with (
        patch("app.core.agents.agent.DataApiClient"),
        patch("app.core.agents.agent.GuardrailNode"),
        patch("app.core.agents.agent.build_chatbot_graph") as mock_build,
    ):
        result_state = {"messages": [AIMessage(content="final answer")]}
        mock_build.return_value = _make_graph_mock(ainvoke_result=result_state)

        from app.core.agents.agent import ChatbotAgent

        agent = ChatbotAgent()
        result = await agent.chat(message="Hello", kb_ids=[])

    assert result["response"] == "final answer"
