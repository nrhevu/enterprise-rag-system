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
