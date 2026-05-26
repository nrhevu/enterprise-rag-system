# Design: Agentic AI Chatbot — Safety Data Governance (VNA)

**Date:** 2026-05-26  
**Status:** Approved  
**Scope:** v1 — ReAct agent + LightRAG Q&A trong data-api; v2 hooks dự trù cho Data Query + Chart

---

## 1. Mục tiêu

Nâng cấp LangGraph agent đang có trong `data-api/` từ kiến trúc linear (guardrail → RAG → END) sang **ReAct agent** với tool-calling. Agent v1 hỗ trợ hỏi đáp tài liệu an toàn hàng không qua LightRAG, tự quyết định khi nào cần search, tự rewrite query. Kiến trúc mở rộng được để thêm data query và chart ở v2 mà không sửa graph hay API.

### Use cases v1
- UC-1: Hỏi đáp tài liệu (ICAO Annexes, thông tư CAAV, quy trình VNA) bằng tiếng Việt hoặc tiếng Anh
- UC-2: Agent tự quyết định khi nào cần tra cứu tài liệu, khi nào trả lời trực tiếp từ context
- UC-3: LLM tự rewrite query thành câu tường minh trước khi gọi search tool

### Use cases v2 (dự trù, chưa implement)
- UC-4: Truy vấn dữ liệu vận hành qua REST API (read-only)
- UC-5: Sinh biểu đồ thống kê (Recharts JSON spec)

---

## 2. Phạm vi thay đổi

Toàn bộ thay đổi nằm trong `data-api/src/app/core/agents/`. Không tạo service mới. Không sửa application layer, infrastructure, hay API contract.

### Những gì KHÔNG thay đổi

| Component | Lý do giữ nguyên |
|---|---|
| `application/controllers/chatbot_controller.py` | API endpoints `/chat` và `/chat/stream` đã đúng |
| `application/services/chatbot_service.py` | Conversation history, agent cache, streaming logic hoạt động tốt |
| `application/services/agent_service.py` | Agent CRUD, KB linking đã đầy đủ |
| `infrastructure/clients/data_api_client.py` | `batch_query_knowledge_bases()` đã hỗ trợ mode GraphRAG |
| `infrastructure/clients/litellm_client.py` | Đã hỗ trợ OpenAI/Gemini |
| `infrastructure/connectors/postgres/` | Schema, repositories giữ nguyên |
| `core/agents/agent.py` | `ChatbotAgent` wrapper interface không đổi |
| `core/agents/state.py` | `ChatbotState` TypedDict đã có `messages` với `add_messages` reducer |

### Những gì THAY ĐỔI trong `core/agents/`

```
core/agents/
├── agent.py           ← không đổi
├── graph_builder.py   ← SỬA: linear graph → ReAct graph
├── state.py           ← không đổi
├── nodes/
│   ├── guardrail.py   ← không đổi
│   └── rag_node.py    ← XOÁ (logic chuyển vào kb_search_tool)
└── tools/             ← THƯ MỤC MỚI
    ├── registry.py        # get_tools(client, kb_ids) → list
    ├── kb_search_tool.py  # ← v1: factory tạo @tool có closure kb_ids
    ├── data_tool.py       # ← v2: stub
    └── chart_tool.py      # ← v2: stub
```

---

## 3. LangGraph Graph Design

### Hiện trạng (linear)

```
START → [guardrail_node] → [rag_node] → END
```

`rag_node` luôn retrieves context rồi generate — LLM không tự quyết định.

### Sau khi sửa (ReAct)

```
START
  ↓
[guardrail_node]   — block unsafe input
  ↓ (guardrail_passed=True)
[react_agent]      — create_react_agent: LLM + tools
  ↓ (conditional, tự động qua tools_condition)
  ├─ tool_calls → [tool_node] → loop về react_agent
  └─ final answer → END
```

**Conditional edge:** nếu guardrail fail → END thẳng (trả error message từ guardrail).

**max_iterations = 10** để tránh infinite loop.

### graph_builder.py (sau khi sửa)

```python
def build_chatbot_graph(
    llm_client: LiteLLMClient,
    data_api_client: DataApiClient,
    kb_ids: list[str],
    model: str = "gemini/gemini-2.0-flash",
    temperature: float = 0.7,
    system_prompt: str = None,
    checkpointer=None,
    guardrail_node=None,
) -> CompiledStateGraph:

    llm = llm_client.get_langchain_llm(model=model, temperature=temperature)
    tools = get_tools(data_api_client=data_api_client, kb_ids=kb_ids)

    react_agent = create_react_agent(
        model=llm,
        tools=tools,
        checkpointer=checkpointer or MemorySaver(),
        state_modifier=system_prompt,  # inject system prompt
    )

    if guardrail_node is None:
        guardrail_node = GuardrailNode()

    builder = StateGraph(ChatbotState)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("react", react_agent)
    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges(
        "guardrail",
        lambda s: "react" if s["guardrail_passed"] else END,
    )
    builder.add_edge("react", END)

    return builder.compile()
```

**Lưu ý:** `ChatbotAgent.stream()` hiện bypass graph để stream trực tiếp qua `_rag_node.stream()`. Sau khi sửa, streaming sẽ dùng `graph.astream_events()` — cần cập nhật phương thức `stream()` trong `agent.py`.

---

## 4. Tool Design

### Search pipeline trong data-api

Search **không dùng `lightrag/`**, toàn bộ nằm trong `data-api/`:
- `DataApiClient.batch_query_knowledge_bases()` → HTTP self-call `POST /api/v1/query/{kb_id}`
- `QueryService.query()` route theo `kb.parser_config.rag_mode`:
  - `classic` — pgvector semantic/hybrid/fuzzy (`DocumentEmbeddingsRepository`)
  - `llm-wiki` — Elasticsearch BM25 + kNN (`ElasticsearchSearchService`)

### Tại sao dùng factory pattern

`kb_ids` được cấu hình per-agent lúc runtime (lấy từ DB qua `AgentRepository`), không phải hardcode. Tool cần closure để capture `kb_ids` — LLM chỉ gọi `kb_search(query="...")` mà không cần biết KB nào.

### v1: kb_search_tool.py

```python
from langchain_core.tools import tool
from pydantic import Field

def make_kb_search_tool(data_api_client: DataApiClient, kb_ids: list[str]):
    """Factory: tạo tool có closure over kb_ids."""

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
    ) -> str:
        """
        Tìm kiếm trong knowledge base tài liệu an toàn hàng không VNA (pgvector + ES).
        Dùng khi cần tra cứu quy trình, quy định pháp lý, văn bản ICAO,
        thông tư CAAV, hoặc hướng dẫn nghiệp vụ nội bộ.
        KHÔNG dùng cho câu hỏi chào hỏi, câu hỏi về lịch sử trò chuyện,
        hoặc câu hỏi không liên quan đến tài liệu hàng không.
        """
        results = await data_api_client.batch_query_knowledge_bases(
            kb_ids=kb_ids,
            query_text=query,
            top_k=10,
        )
        return _format_results(results)

    return kb_search


def _format_results(results: list[dict]) -> str:
    """Format kết quả search thành string context cho LLM."""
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

**Cơ chế query rewriting:** `Field(description=...)` là instruction trực tiếp cho LLM khi điền argument. Docstring của tool hướng dẫn LLM khi nào nên gọi, khi nào không.

### Tool Registry: registry.py

```python
def get_tools(data_api_client: DataApiClient, kb_ids: list[str]) -> list:
    tools = [make_kb_search_tool(data_api_client, kb_ids)]
    # tools.append(make_data_tool(...))   # v2: uncomment
    # tools.append(make_chart_tool(...))  # v2: uncomment
    return tools
```

### v2 stubs

`data_tool.py` và `chart_tool.py` tồn tại như file stub: `@tool` decorator, docstring mô tả interface, body raise `NotImplementedError`. Không được đăng ký trong `get_tools()` cho đến khi implement.

---

## 5. Cập nhật agent.py — Streaming

Hiện tại `ChatbotAgent.stream()` bypass graph, gọi thẳng `_rag_node.stream()`. Sau khi xoá `rag_node`, phương thức này cần dùng `graph.astream_events()` để stream LLM tokens qua ReAct loop:

```python
async def stream(self, message, kb_ids, conversation_id=None, history=None):
    """Stream via graph.astream_events — yields token strings."""
    state = self._build_initial_state(message, kb_ids, history)
    config = {"configurable": {"thread_id": conversation_id}} if conversation_id else {}

    async for event in self.graph.astream_events(state, config=config, version="v2"):
        if event["event"] == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.content:
                yield chunk.content
```

`ChatbotService.stream_chat()` không cần thay đổi — nó chỉ iterate `chatbot_agent.stream()` và yield `{"type": "delta", "content": chunk}`.

---

## 6. API Contract (không thay đổi)

Endpoints hiện tại giữ nguyên hoàn toàn:

```
POST /api/v1/agents/{agent_id}/chat          — sync response
POST /api/v1/agents/{agent_id}/chat/stream   — SSE streaming
GET  /api/v1/agents                          — list agents
POST /api/v1/agents                          — create agent
POST /api/v1/agents/{agent_id}/kb            — link KB
```

SSE event format (không đổi):
```
data: {"type": "meta", "conversation_id": "..."}
data: {"type": "delta", "content": "Theo "}
data: {"type": "delta", "content": "ICAO Annex 13..."}
data: [DONE]
```

---

## 7. Integration với app/ frontend

`app/backend/src/routes/agent.ts` là stub hiện tại. Sẽ được cập nhật để proxy tới `data-api` thay vì trả cứng "chưa kích hoạt":

```typescript
// app/backend/src/routes/agent.ts — sửa stub thành proxy
router.post("/:agentId/stream", async (req, res, next) => {
  const { message, userId, conversationId } = req.body;
  const upstream = await fetch(
    `${DATA_API_URL}/api/v1/agents/${req.params.agentId}/chat/stream`,
    { method: "POST", body: JSON.stringify({ message, user_id: userId, conversation_id: conversationId }) }
  );
  upstream.body!.pipeTo(new WritableStream({ write: (c) => res.write(c) }))
    .finally(() => res.end());
});
```

`app/frontend` thêm trang `/agent` dùng lại Chat UI components, follow design system `DESIGN.md`.

---

## 8. Docker Compose

Không cần thêm service mới. Search pipeline (`pgvector` + `Elasticsearch`) đã chạy trong `docker-compose.yaml` hiện tại qua `data-api`. Không cần lightrag server riêng.

---

## 9. Error Handling

| Lỗi | Xử lý | User thấy |
|---|---|---|
| Guardrail fail | `guardrail_passed=False` → END với error message | SSE delta chứa error message |
| LightRAG timeout | tool trả `"Không tìm thấy thông tin liên quan."` | LLM tự nói không có nguồn |
| LLM rate limit | LiteLLMClient retry logic hiện có | SSE stream ngắt, client retry |
| Agent infinite loop | `max_iterations=10` trong graph config | Partial answer |
| KB không có dữ liệu | Tool trả empty, LLM tự nhận biết | "Tài liệu chưa có thông tin về vấn đề này" |

---

## 10. Extensibility — Thêm tool v2

Để thêm `data_query` tool:
1. Implement `data_tool.py` với `make_data_tool()` factory
2. Uncomment 1 dòng trong `registry.py`
3. Thêm handler cho event type mới ở frontend nếu cần

Graph, API contract, `ChatbotService`, `ChatbotController` — không cần thay đổi.

---

## 11. Out of Scope (v1)

- Text-to-SQL / Data Lake query
- Chart generation
- Incident classification
- OCR pipeline
- Authentication (đã có ở app/backend gateway)
- Multi-tenant session isolation nâng cao
