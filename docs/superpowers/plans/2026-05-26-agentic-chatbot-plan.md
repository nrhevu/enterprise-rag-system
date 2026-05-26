# Agentic Chatbot — ReAct Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the existing LangGraph agent in `data-api/src/app/core/agents/` from a linear graph (`START → Guardrail → RAG → END`) to a ReAct agent with tool-calling, so the LLM can self-decide when to search the knowledge base and auto-rewrite queries.

**Architecture:** Custom `StateGraph` with three nodes — `guardrail`, `agent` (LLM+tools via `bind_tools`), `tools` (`ToolNode`). A `kb_search` tool wraps `DataApiClient.batch_query_knowledge_bases()` and reads `kb_ids` from graph state via `InjectedState`, keeping the agent cache in `ChatbotService` intact. The `app/backend` agent route becomes an SSE proxy to data-api.

**Tech Stack:** LangGraph ≥ 0.3.0, langchain-openai ≥ 0.3.0 (both already in `requirements.txt`), ChatOpenAI pointed at existing LiteLLM proxy (`LITELLM_API_BASE`/`LITELLM_API_KEY`), pydantic `Field` for LLM query-rewriting guidance.

---

## File Map

| Action | Path |
|--------|------|
| **Create** | `data-api/src/app/core/agents/tools/__init__.py` |
| **Create** | `data-api/src/app/core/agents/tools/kb_search_tool.py` |
| **Create** | `data-api/src/app/core/agents/tools/registry.py` |
| **Create** | `data-api/src/app/core/agents/tools/data_tool.py` |
| **Create** | `data-api/src/app/core/agents/tools/chart_tool.py` |
| **Create** | `data-api/tests/unit/test_kb_search_tool.py` |
| **Rewrite** | `data-api/src/app/core/agents/graph_builder.py` |
| **Create** | `data-api/tests/unit/test_graph_builder.py` |
| **Rewrite** | `data-api/src/app/core/agents/agent.py` |
| **Create** | `data-api/tests/unit/test_chatbot_agent.py` |
| **Delete** | `data-api/src/app/core/agents/nodes/rag_node.py` |
| **Modify** | `app/backend/src/config/env.ts` |
| **Rewrite** | `app/backend/src/routes/agent.ts` |

---

## Task 1 — Create tools/ directory

**Files:**
- Create: `data-api/src/app/core/agents/tools/__init__.py`
- Create: `data-api/src/app/core/agents/tools/kb_search_tool.py`
- Create: `data-api/src/app/core/agents/tools/registry.py`
- Create: `data-api/src/app/core/agents/tools/data_tool.py`
- Create: `data-api/src/app/core/agents/tools/chart_tool.py`
- Test: `data-api/tests/unit/test_kb_search_tool.py`

- [ ] **Step 1: Write the failing tests for `_format_results` and `make_kb_search_tool`**

Create `data-api/tests/unit/test_kb_search_tool.py`:

```python
import os
import sys

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
os.environ.setdefault("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/")
os.environ.setdefault("BUCKET_NAME", "test-bucket")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from unittest.mock import AsyncMock, MagicMock
import pytest
from langchain_core.messages import AIMessage
from langgraph.prebuilt import ToolNode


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

    tool_call = {
        "name": "kb_search",
        "args": {"query": "ICAO Annex 13 quy định về điều tra tai nạn hàng không"},
        "id": "call_1",
        "type": "tool_call",
    }
    ai_msg = AIMessage(content="", tool_calls=[tool_call])
    state = {
        "messages": [ai_msg],
        "kb_ids": ["kb-abc", "kb-xyz"],
        "agent_id": "",
        "user_id": "",
        "guardrail_passed": True,
        "context": None,
    }

    tool_node = ToolNode([tool])
    result = await tool_node.ainvoke(state)

    mock_client.batch_query_knowledge_bases.assert_called_once_with(
        kb_ids=["kb-abc", "kb-xyz"],
        query_text="ICAO Annex 13 quy định về điều tra tai nạn hàng không",
        top_k=10,
    )
    assert "relevant doc" in result["messages"][-1].content


def test_get_tools_returns_one_tool():
    from app.core.agents.tools.registry import get_tools

    mock_client = MagicMock()
    tools = get_tools(mock_client)
    assert len(tools) == 1
    assert tools[0].name == "kb_search"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd data-api && python -m pytest tests/unit/test_kb_search_tool.py -v
```

Expected: `ModuleNotFoundError: No module named 'app.core.agents.tools'`

- [ ] **Step 3: Create `tools/__init__.py`**

```python
```
(empty file)

- [ ] **Step 4: Create `tools/kb_search_tool.py`**

```python
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import Field

from app.infrastructure.clients.data_api_client import DataApiClient


def make_kb_search_tool(data_api_client: DataApiClient):
    """Factory: returns kb_search tool with data_api_client in closure."""

    @tool
    async def kb_search(
        query: str = Field(
            description=(
                "Câu hỏi tường minh, đầy đủ ngữ cảnh nghiệp vụ hàng không, "
                "đã loại bỏ đại từ và từ viết tắt. "
                "Ví dụ ĐÚNG: 'ICAO Annex 13 quy định về điều tra tai nạn hàng không'. "
                "Ví dụ SAI: 'nó quy định gì về điều đó?'"
            )
        ),
        search_type: str = Field(
            default="hybrid",
            description="Loại search: 'semantic' (vector), 'hybrid' (vector + full-text), 'fuzzy'",
        ),
        state: Annotated[dict, InjectedState] = None,
    ) -> str:
        """
        Tìm kiếm trong knowledge base tài liệu an toàn hàng không VNA (pgvector + ES).
        Dùng khi cần tra cứu quy trình, quy định pháp lý, văn bản ICAO, thông tư CAAV,
        hoặc hướng dẫn nghiệp vụ nội bộ.
        KHÔNG dùng cho câu hỏi chào hỏi, câu hỏi về lịch sử trò chuyện,
        hoặc câu hỏi không liên quan đến tài liệu hàng không.
        """
        kb_ids = (state or {}).get("kb_ids", [])
        results = await data_api_client.batch_query_knowledge_bases(
            kb_ids=kb_ids,
            query_text=query,
            top_k=10,
        )
        return _format_results(results)

    return kb_search


def _format_results(results: list) -> str:
    parts = []
    for r in results:
        if not r.get("success"):
            continue
        data = r.get("data", {})
        chunks = data.get("results") or data.get("chunks") or []
        if isinstance(chunks, list):
            for c in chunks:
                text = c.get("parent_text") or c.get("content") or c.get("text", "")
                if text:
                    parts.append(text)
        elif isinstance(data.get("context"), str):
            parts.append(data["context"])
    return "\n\n---\n\n".join(parts) if parts else "Không tìm thấy thông tin liên quan."
```

- [ ] **Step 5: Create `tools/registry.py`**

```python
from app.infrastructure.clients.data_api_client import DataApiClient
from app.core.agents.tools.kb_search_tool import make_kb_search_tool


def get_tools(data_api_client: DataApiClient) -> list:
    tools = [make_kb_search_tool(data_api_client)]
    # tools.append(make_data_tool(data_api_client))   # v2: uncomment
    # tools.append(make_chart_tool())                  # v2: uncomment
    return tools
```

- [ ] **Step 6: Create `tools/data_tool.py` (v2 stub)**

```python
from langchain_core.tools import tool


@tool
async def data_query(sql: str) -> str:
    """Query operational data via REST API (read-only). NOT YET IMPLEMENTED."""
    raise NotImplementedError("data_query is a v2 stub — not yet implemented")
```

- [ ] **Step 7: Create `tools/chart_tool.py` (v2 stub)**

```python
from langchain_core.tools import tool


@tool
async def chart_generate(spec: str) -> str:
    """Generate a Recharts JSON chart spec from data. NOT YET IMPLEMENTED."""
    raise NotImplementedError("chart_generate is a v2 stub — not yet implemented")
```

- [ ] **Step 8: Run tests to confirm they pass**

```bash
cd data-api && python -m pytest tests/unit/test_kb_search_tool.py -v
```

Expected: 5 passed

- [ ] **Step 9: Commit**

```bash
git add data-api/src/app/core/agents/tools/ data-api/tests/unit/test_kb_search_tool.py
git commit -m "feat(agent): add tools/ directory with kb_search_tool, registry, v2 stubs"
```

---

## Task 2 — Rewrite graph_builder.py

**Files:**
- Rewrite: `data-api/src/app/core/agents/graph_builder.py`
- Create: `data-api/tests/unit/test_graph_builder.py`

- [ ] **Step 1: Write the failing tests**

Create `data-api/tests/unit/test_graph_builder.py`:

```python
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
    """Return a mock ChatOpenAI that returns an AIMessage."""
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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd data-api && python -m pytest tests/unit/test_graph_builder.py -v
```

Expected: `ImportError` — `AgentNode` not in graph_builder

- [ ] **Step 3: Rewrite `graph_builder.py`**

```python
"""LangGraph chatbot graph builder — ReAct agent with tool-calling.

Graph: START → guardrail → agent ⇄ tools → END
"""

import logging
from typing import Optional, List

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.configurations.configurations import settings
from app.core.agents.nodes.guardrail_node import GuardrailNode
from app.core.agents.state import ChatbotState
from app.core.agents.tools.registry import get_tools
from app.infrastructure.clients.data_api_client import DataApiClient


logger = logging.getLogger(__name__)


class AgentNode:
    """LLM node with tools bound; prepends system prompt on each call."""

    def __init__(self, llm, tools: list, system_prompt: Optional[str] = None):
        self.llm_with_tools = llm.bind_tools(tools)
        self.system_prompt = system_prompt

    async def __call__(self, state: ChatbotState) -> dict:
        messages: List[BaseMessage] = list(state["messages"])
        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages
        response = await self.llm_with_tools.ainvoke(messages)
        return {"messages": [response]}


def build_chatbot_graph(
    data_api_client: DataApiClient,
    model: str = "gemini/gemini-2.0-flash",
    temperature: float = 0.7,
    system_prompt: Optional[str] = None,
    checkpointer=None,
    guardrail_node: Optional[GuardrailNode] = None,
) -> CompiledStateGraph:
    """Build the ReAct chatbot graph.

    Args:
        data_api_client: Used by kb_search tool for self-call queries.
        model: LLM model name (passed through LiteLLM proxy).
        temperature: LLM sampling temperature.
        system_prompt: Injected as SystemMessage before each agent step.
        checkpointer: State persistence; defaults to MemorySaver.
        guardrail_node: Pre-instantiated guardrail; created if None.
    """
    llm = ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=settings.LITELLM_API_KEY,
        base_url=settings.LITELLM_API_BASE,
    )
    tools = get_tools(data_api_client)
    agent_node = AgentNode(llm=llm, tools=tools, system_prompt=system_prompt)
    tool_node = ToolNode(tools)

    if guardrail_node is None:
        guardrail_node = GuardrailNode()

    builder = StateGraph(ChatbotState)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)
    builder.add_edge(START, "guardrail")
    builder.add_edge("guardrail", "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    logger.info("Chatbot ReAct graph built with model: %s", model)
    return builder.compile(checkpointer=checkpointer or MemorySaver())
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd data-api && python -m pytest tests/unit/test_graph_builder.py -v
```

Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add data-api/src/app/core/agents/graph_builder.py data-api/tests/unit/test_graph_builder.py
git commit -m "feat(agent): rewrite graph_builder to ReAct — AgentNode + ToolNode + tools_condition"
```

---

## Task 3 — Update agent.py

**Files:**
- Rewrite: `data-api/src/app/core/agents/agent.py`
- Create: `data-api/tests/unit/test_chatbot_agent.py`

- [ ] **Step 1: Write the failing tests**

Create `data-api/tests/unit/test_chatbot_agent.py`:

```python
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
    """Minimal graph mock for ChatbotAgent tests."""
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
            # unreachable; makes this an async generator
            yield  # noqa: unreachable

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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd data-api && python -m pytest tests/unit/test_chatbot_agent.py -v
```

Expected: `ImportError` — old `agent.py` imports `RAGNode` and `LiteLLMClient` which will still work, but `build_chatbot_graph` signature mismatch will cause failures.

- [ ] **Step 3: Rewrite `agent.py`**

```python
"""Chatbot agent wrapper — ReAct agent via LangGraph."""

import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage

from app.core.agents.graph_builder import build_chatbot_graph
from app.core.agents.nodes.guardrail_node import GuardrailNode
from app.core.agents.state import ChatbotState
from app.exceptions import GuardrailError
from app.infrastructure.clients.data_api_client import DataApiClient


logger = logging.getLogger(__name__)


class ChatbotAgent:
    """Wrapper for the chatbot LangGraph ReAct agent."""

    def __init__(
        self,
        model: str = "gemini/gemini-2.0-flash",
        temperature: float = 0.7,
        system_prompt: str = None,
    ):
        self.model = model
        self.temperature = temperature
        self.system_prompt = system_prompt

        self.data_api_client = DataApiClient()
        self._guardrail_node = GuardrailNode()

        self.graph = build_chatbot_graph(
            data_api_client=self.data_api_client,
            model=model,
            temperature=temperature,
            system_prompt=system_prompt,
            guardrail_node=self._guardrail_node,
        )

    def _build_initial_state(
        self,
        message: str,
        kb_ids: List[str],
        history: Optional[List] = None,
    ) -> ChatbotState:
        messages = list(history or [])
        messages.append(HumanMessage(content=message))
        return {
            "messages": messages,
            "agent_id": "",
            "user_id": "",
            "kb_ids": kb_ids,
            "guardrail_passed": False,
            "context": None,
        }

    async def chat(
        self,
        message: str,
        kb_ids: List[str],
        conversation_id: Optional[str] = None,
        history: Optional[List] = None,
    ) -> Dict[str, Any]:
        """Send a message and get a full response."""
        initial_state = self._build_initial_state(message, kb_ids, history)
        config = {"configurable": {"thread_id": conversation_id}} if conversation_id else {}

        result = await self.graph.ainvoke(initial_state, config=config)

        ai_message = None
        for msg in reversed(result.get("messages", [])):
            if isinstance(msg, AIMessage):
                ai_message = msg.content
                break

        return {
            "response": ai_message,
            "context": result.get("context"),
        }

    async def stream(
        self,
        message: str,
        kb_ids: List[str],
        conversation_id: Optional[str] = None,
        history: Optional[List] = None,
    ) -> AsyncIterator[str]:
        """Stream response tokens via graph.astream_events."""
        state = self._build_initial_state(message, kb_ids, history)
        config = {"configurable": {"thread_id": conversation_id}} if conversation_id else {}

        try:
            async for event in self.graph.astream_events(state, config=config, version="v2"):
                if event["event"] == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    if hasattr(chunk, "content") and chunk.content:
                        yield chunk.content
        except GuardrailError as e:
            yield str(e)
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
cd data-api && python -m pytest tests/unit/test_chatbot_agent.py -v
```

Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add data-api/src/app/core/agents/agent.py data-api/tests/unit/test_chatbot_agent.py
git commit -m "feat(agent): update ChatbotAgent — remove RAGNode, stream via graph.astream_events"
```

---

## Task 4 — Delete rag_node.py

**Files:**
- Delete: `data-api/src/app/core/agents/nodes/rag_node.py`

- [ ] **Step 1: Verify no remaining imports of rag_node**

```bash
grep -r "rag_node\|RAGNode" data-api/src/ --include="*.py"
```

Expected: zero matches (after Task 3 rewrote `agent.py` and Task 2 rewrote `graph_builder.py`).

- [ ] **Step 2: Delete the file**

```bash
rm data-api/src/app/core/agents/nodes/rag_node.py
```

- [ ] **Step 3: Run the full test suite to confirm nothing broke**

```bash
cd data-api && python -m pytest tests/ -v
```

Expected: all previously passing tests still pass, no import errors.

- [ ] **Step 4: Commit**

```bash
git add -u data-api/src/app/core/agents/nodes/rag_node.py
git commit -m "chore(agent): delete rag_node.py — logic replaced by kb_search_tool"
```

---

## Task 5 — Update app/backend: env + SSE proxy

**Files:**
- Modify: `app/backend/src/config/env.ts`
- Rewrite: `app/backend/src/routes/agent.ts`

- [ ] **Step 1: Add `DATA_API_URL` to `env.ts`**

In `app/backend/src/config/env.ts`, add one line inside the `schema` object, after `DOCUMENT_PARSER_TIMEOUT_MS`:

```typescript
  DATA_API_URL: z.string().url().default("http://localhost:8000"),
```

Full `schema` block after the change:
```typescript
const schema = z.object({
  NODE_ENV: z.enum(["development", "production", "test"]).default("development"),
  PORT: z.coerce.number().int().positive().default(8000),
  CORS_ORIGINS: z.string().default("http://localhost:5173"),

  DOCUMENT_PARSER_BASE_URL: z.string().url().default("http://localhost:9000"),
  DOCUMENT_PARSER_TIMEOUT_MS: z.coerce.number().int().positive().default(300_000),
  DATA_API_URL: z.string().url().default("http://localhost:8000"),

  QDRANT_URL: z.string().url().default("http://localhost:6333"),
  // ... rest unchanged
});
```

- [ ] **Step 2: Verify TypeScript compiles after env.ts change**

```bash
cd app/backend && npx tsc --noEmit
```

Expected: no errors

- [ ] **Step 3: Rewrite `app/backend/src/routes/agent.ts`**

```typescript
import { Router } from "express";
import { z } from "zod";

import { env } from "../config/env.js";

const streamBody = z.object({
  message: z.string().min(1),
  userId: z.string().optional(),
  conversationId: z.string().optional(),
});

export function agentRouter() {
  const router = Router();

  router.get("/tools", (_req, res) => {
    res.json({ tools: ["kb_search"] });
  });

  router.post("/:agentId/stream", async (req, res, next) => {
    try {
      const { message, userId, conversationId } = streamBody.parse(req.body);
      const { agentId } = req.params;

      res.setHeader("Content-Type", "text/event-stream");
      res.setHeader("Cache-Control", "no-cache");
      res.setHeader("Connection", "keep-alive");

      const upstream = await fetch(
        `${env.DATA_API_URL}/api/v1/agents/${agentId}/chat/stream`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message,
            user_id: userId ?? "",
            conversation_id: conversationId,
          }),
        }
      );

      if (!upstream.ok) {
        res.status(upstream.status).end();
        return;
      }

      const reader = upstream.body!.getReader();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        res.write(value);
      }
      res.end();
    } catch (err) {
      next(err);
    }
  });

  return router;
}
```

- [ ] **Step 4: Verify TypeScript compiles after agent.ts change**

```bash
cd app/backend && npx tsc --noEmit
```

Expected: no errors

- [ ] **Step 5: Commit**

```bash
git add app/backend/src/config/env.ts app/backend/src/routes/agent.ts
git commit -m "feat(backend): add DATA_API_URL env var + proxy agent SSE to data-api"
```

---

## Self-Review

**Spec coverage check:**

| Spec requirement | Task |
|---|---|
| `tools/kb_search_tool.py` with `InjectedState` for kb_ids | Task 1 |
| `tools/registry.py` — `get_tools(data_api_client)` | Task 1 |
| `data_tool.py`, `chart_tool.py` stubs | Task 1 |
| `graph_builder.py` — `AgentNode` + `ToolNode` + `tools_condition` | Task 2 |
| `graph_builder.py` — `ChatOpenAI` via LiteLLM proxy | Task 2 |
| `agent.py` — remove `LiteLLMClient`/`RAGNode` | Task 3 |
| `agent.py` — `stream()` via `graph.astream_events()` | Task 3 |
| `agent.py` — catch `GuardrailError` in `stream()` | Task 3 |
| Delete `rag_node.py` | Task 4 |
| `app/backend/src/config/env.ts` — add `DATA_API_URL` | Task 5 |
| `app/backend/src/routes/agent.ts` — SSE proxy | Task 5 |

**Type consistency check:**
- `AgentNode` defined in Task 2, used only within `graph_builder.py` — no cross-task type drift
- `get_tools(data_api_client)` signature in registry matches usage in `graph_builder.py` — consistent
- `build_chatbot_graph(data_api_client, model, ...)` matches call in `agent.py` Task 3 — consistent
- `ChatbotAgent.stream()` signature unchanged — `ChatbotService` unmodified — consistent

**Placeholder scan:** No TBDs, all code blocks are complete.

**`ChatbotService` unchanged:** Tasks only modify `core/agents/` and `app/backend/` — `chatbot_service.py`, `chatbot_controller.py`, `agent_service.py`, `data_api_client.py` are untouched.
