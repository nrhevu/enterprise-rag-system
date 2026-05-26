"""LangGraph chatbot graph builder — ReAct agent with tool-calling.

Graph: START → guardrail → agent ⇄ tools → END
"""

import logging
from typing import List, Optional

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
