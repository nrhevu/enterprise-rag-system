import os
import sys

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
os.environ.setdefault("BUCKET_NAME", "test-bucket")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


def _make_mock_llm(tool_calls=None, response_content="answer"):
    msg = AIMessage(content=response_content, tool_calls=tool_calls or [])
    llm = MagicMock()
    llm.bind_tools = MagicMock(return_value=llm)
    llm.ainvoke = AsyncMock(return_value=msg)
    return llm


async def test_agent_node_prepends_system_prompt():
    from app.core.agents.graph_builder import AgentNode
    from app.core.agents.state import ChatbotState

    llm = _make_mock_llm()
    node = AgentNode(llm=llm, tools=[], system_prompt="You are a safety expert.")

    state: ChatbotState = {
        "messages": [HumanMessage(content="Hello")],
        "agent_id": "",
        "user_id": "",
        "kb_ids": [],
        "guardrail_passed": True,
        "context": None,
    }

    result = await node(state)

    called_messages = llm.ainvoke.call_args[0][0]
    assert isinstance(called_messages[0], SystemMessage)
    assert called_messages[0].content == "You are a safety expert."
    assert isinstance(result["messages"][0], AIMessage)


async def test_agent_node_no_system_prompt():
    from app.core.agents.graph_builder import AgentNode

    llm = _make_mock_llm()
    node = AgentNode(llm=llm, tools=[], system_prompt=None)

    state = {
        "messages": [HumanMessage(content="Hello")],
        "agent_id": "",
        "user_id": "",
        "kb_ids": [],
        "guardrail_passed": True,
        "context": None,
    }

    await node(state)

    called_messages = llm.ainvoke.call_args[0][0]
    assert not isinstance(called_messages[0], SystemMessage)


def test_build_chatbot_graph_returns_compiled_graph():
    from app.core.agents.graph_builder import build_chatbot_graph
    from langgraph.graph.state import CompiledStateGraph

    mock_client = MagicMock()

    with patch("app.core.agents.graph_builder.ChatOpenAI") as MockLLM:
        mock_llm = _make_mock_llm()
        MockLLM.return_value = mock_llm

        graph = build_chatbot_graph(
            data_api_client=mock_client,
            model="gemini/gemini-2.0-flash",
            temperature=0.7,
            system_prompt="test prompt",
        )

    assert isinstance(graph, CompiledStateGraph)
    assert set(graph.nodes.keys()) >= {"guardrail", "agent", "tools"}
