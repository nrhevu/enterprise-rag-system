# Design: Agentic AI Chatbot — Safety Data Governance (VNA)

**Date:** 2026-05-26  
**Status:** Approved  
**Scope:** v1 — LightRAG Q&A core; v2 hooks dự trù cho Data Query + Chart

---

## 1. Mục tiêu

Xây dựng `agent-service` — một Python microservice chứa LangGraph ReAct agent cho hệ thống AI Safety Data Governance của Vietnam Airlines. Agent v1 hỗ trợ hỏi đáp tài liệu an toàn hàng không qua LightRAG với kiến trúc mở rộng được cho các tính năng phân tích dữ liệu và biểu đồ ở v2.

### Use cases v1
- UC-1: Hỏi đáp tài liệu (ICAO Annexes, thông tư CAAV, quy trình VNA) bằng tiếng Việt hoặc tiếng Anh
- UC-2: Agent tự quyết định khi nào cần tra cứu tài liệu, khi nào trả lời trực tiếp
- UC-3: Agent tự rewrite query thành câu tường minh trước khi search

### Use cases v2 (dự trù, chưa implement)
- UC-4: Truy vấn dữ liệu vận hành qua REST API (read-only)
- UC-5: Sinh biểu đồ thống kê (Recharts JSON spec)

---

## 2. Kiến trúc tổng thể

```
[React Frontend]
      ↕ HTTP / SSE
[app/backend — Node.js/Express]  ← API Gateway, Auth, Rate Limit
      ↕ HTTP proxy
[agent-service — Python/FastAPI]  ← NEW: LangGraph ReAct Agent
      ↕ HTTP
[lightrag server — port 9621]    ← lightrag/api/lightrag_server.py
      ↕ (internal)
[PostgreSQL · Qdrant · Redis]
```

### Service responsibilities

| Service | Role | Thay đổi |
|---|---|---|
| `agent-service` | LangGraph agent, tool execution | **Mới hoàn toàn** |
| `app/backend` | API Gateway, proxy `/api/agent` | Sửa stub → proxy SSE |
| `lightrag server` | Knowledge graph RAG | Thêm vào docker-compose |
| `app/frontend` | Chat UI, Agent page | Thêm trang Agent Chat |
| `data-api` | Document ingestion, KB mgmt | Không thay đổi |

---

## 3. agent-service — Cấu trúc

### Directory layout (chuẩn LangGraph application)

```
agent-service/
├── src/
│   ├── graph/
│   │   ├── state.py          # AgentState TypedDict
│   │   ├── builder.py        # build_agent_graph() → CompiledStateGraph
│   │   └── nodes/
│   │       ├── guardrail.py  # Input safety check
│   │       └── agent_node.py # ReAct LLM node
│   ├── tools/
│   │   ├── registry.py       # get_tools() → list[@tool]
│   │   ├── lightrag_tool.py  # ← v1: LightRAG search tool
│   │   ├── data_tool.py      # ← v2: REST API query tool (stub)
│   │   └── chart_tool.py     # ← v2: Chart JSON spec tool (stub)
│   ├── api/
│   │   ├── routes.py         # FastAPI: POST /invoke, POST /stream, GET /health
│   │   └── schemas.py        # Pydantic: AgentRequest, AgentResponse, SSEEvent
│   ├── clients/
│   │   └── lightrag_client.py  # Async HTTP client for lightrag server
│   ├── config.py             # Pydantic Settings từ .env
│   └── main.py               # FastAPI app entry point
├── tests/
│   ├── test_lightrag_tool.py
│   ├── test_graph.py
│   └── test_api.py
├── Dockerfile
├── requirements.txt
└── .env.sample
```

### Các dependencies chính

```
langgraph>=0.2
langchain-core>=0.3
langchain-openai>=0.2      # hoặc langchain-google-genai
httpx>=0.27                # async HTTP client cho lightrag
fastapi>=0.115
uvicorn>=0.30
pydantic-settings>=2.0
```

---

## 4. LangGraph Graph Design

### AgentState

```python
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    thread_id: str
    role: Literal["staff", "safety_expert", "admin", "leadership"]
```

### Graph topology (ReAct)

```
START
  ↓
[guardrail_node]   — block unsafe input, set error message
  ↓
[agent_node]       — LLM với tools binding (create_react_agent)
  ↓ (conditional edge)
  ├─ tool_calls present → [tool_node] → loop về agent_node
  └─ final answer       → END
```

**Conditional edge logic** (tự động qua `tools_condition` của LangGraph):
- LLM trả về `AIMessage` có `tool_calls` → chuyển sang `tool_node`
- LLM trả về `AIMessage` không có `tool_calls` → END

**max_iterations = 10** để tránh loop vô tận.

### builder.py

```python
def build_agent_graph(config: AgentConfig) -> CompiledStateGraph:
    llm = _build_llm(config)  # OpenAI hoặc Gemini qua env var
    tools = get_tools(config)  # từ tools/registry.py
    
    agent = create_react_agent(
        model=llm,
        tools=tools,
        checkpointer=MemorySaver(),
    )
    return agent
```

---

## 5. Tool Design

### v1: lightrag_search

```python
@tool
async def lightrag_search(
    query: str = Field(
        description=(
            "Câu hỏi tường minh, đầy đủ ngữ cảnh nghiệp vụ hàng không, "
            "đã loại bỏ đại từ và từ viết tắt. "
            "Ví dụ: thay 'nó quy định gì?' bằng "
            "'ICAO Annex 13 quy định về điều tra sự cố và nghĩa vụ báo cáo của hãng bay'."
        )
    ),
    mode: Literal["naive", "local", "global", "hybrid"] = "hybrid",
) -> str:
    """
    Tìm kiếm trong knowledge base tài liệu an toàn hàng không VNA.
    Dùng khi cần tra cứu quy trình, quy định, văn bản pháp lý, 
    hoặc hướng dẫn nghiệp vụ. KHÔNG dùng cho câu hỏi chung không 
    liên quan đến tài liệu hàng không.
    """
    return await lightrag_client.query(query=query, mode=mode)
```

**Cơ chế query rewriting:** `Field(description=...)` và docstring là instruction trực tiếp cho LLM khi điền argument — LLM tự reformulate câu hỏi gốc thành query tường minh trước khi call.

### Tool Registry (extensibility pattern)

```python
# tools/registry.py
def get_tools(config: AgentConfig) -> list:
    tools = [lightrag_search]           # v1
    # tools += [data_query]             # v2: uncomment
    # tools += [generate_chart]         # v2: uncomment
    return tools
```

### v2 stubs (dự trù sẵn, chưa implement)

`data_tool.py` và `chart_tool.py` tồn tại như file stub với `@tool` decorator và docstring mô tả interface. Không có logic thực, chỉ raise `NotImplementedError`. Điều này đảm bảo registry pattern hoạt động đúng khi v2 được implement.

---

## 6. API Contract

### POST /invoke (sync — dùng cho testing)

```json
// Request
{ "question": "string", "thread_id": "uuid", "role": "staff" }

// Response
{
  "answer": "string",
  "citations": [{"source": "string", "section": "string", "snippet": "string"}],
  "tools_used": ["lightrag_search"]
}
```

### POST /stream (SSE — dùng cho production)

```
// Request: same as /invoke

// SSE event stream:
data: {"type": "tool_start", "name": "lightrag_search", "query": "...rewritten query..."}
data: {"type": "delta", "text": "Theo "}
data: {"type": "delta", "text": "ICAO Annex 13..."}
data: {"type": "citation", "sources": [...]}
data: {"type": "done", "tools_used": ["lightrag_search"]}

// Error case:
data: {"type": "error", "message": "Câu hỏi không phù hợp"}

// v2 (dự trù, schema đã định nghĩa):
data: {"type": "chart", "chartType": "bar", "data": [...], "title": "..."}
```

**Lý do dự trù `"chart"` event ngay từ v1:** Frontend đã có thể xử lý event type này (render Recharts) mà không cần thay đổi API contract khi v2 ra.

### GET /health

```json
{ "status": "ok", "lightrag": "reachable" | "unreachable" }
```

---

## 7. Integration — app/backend (Node.js)

Thay đổi duy nhất: sửa `app/backend/src/routes/agent.ts` từ stub thành SSE proxy.

```typescript
// app/backend/src/routes/agent.ts
router.post("/stream", async (req, res, next) => {
  try {
    const { question, role } = agentQuery.parse(req.body);
    const threadId = req.headers["x-thread-id"] as string ?? randomUUID();

    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");

    const upstream = await fetch(`${config.AGENT_SERVICE_URL}/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, thread_id: threadId, role }),
    });

    // Pipe SSE stream trực tiếp về browser
    upstream.body!.pipeTo(
      new WritableStream({ write: (chunk) => res.write(chunk) })
    ).finally(() => res.end());
  } catch (err) {
    next(err);
  }
});
```

Thêm `AGENT_SERVICE_URL=http://agent-service:8000` vào `.env`.

---

## 8. Frontend — Agent Chat Page

Thêm trang `/agent` vào `app/frontend/src/pages/AgentChat.tsx`. Tái sử dụng Chat UI components hiện có, bổ sung:

- Hiển thị `tool_start` event dạng spinner "Đang tra cứu tài liệu..."
- Render `citation` event thành danh sách trích dẫn có thể expand
- Handler cho `chart` event (v2): render `<Recharts/>` component
- Follow design system `DESIGN.md`: cream background `#f7f4ed`, charcoal text `#1c1c1c`

---

## 9. Docker Compose

Thêm 2 services vào `docker-compose.yml`:

```yaml
services:
  # ... existing services ...

  lightrag:
    build: ./lightrag
    ports: ["9621:9621"]
    environment:
      - LLM_BINDING=openai          # hoặc gemini
      - LLM_MODEL=gpt-4o-mini
      - EMBEDDING_MODEL=text-embedding-3-small
    volumes:
      - lightrag-data:/app/data

  agent-service:
    build: ./agent-service
    ports: ["8000:8000"]
    environment:
      - LIGHTRAG_URL=http://lightrag:9621
      - LLM_PROVIDER=openai          # hoặc gemini — dùng env var
      - LLM_MODEL=gpt-4o-mini
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    depends_on:
      - lightrag

volumes:
  lightrag-data:
```

---

## 10. Error Handling

| Lỗi | Xử lý | User thấy |
|---|---|---|
| Guardrail fail | Trả lỗi ngay, không gọi LLM | SSE `{"type":"error","message":"Câu hỏi không phù hợp"}` |
| LightRAG timeout (>10s) | Retry 1 lần, tool trả empty string | LLM trả lời "không tìm thấy thông tin trong tài liệu" |
| LLM rate limit | Exponential backoff, max 3 retries | SSE error sau 3 lần thất bại |
| Agent infinite loop | `max_iterations=10` trong graph config | Partial answer với warning |
| LightRAG service down | Health check trả `"unreachable"`, 503 | "Dịch vụ tạm thời không khả dụng" |
| Node.js → agent-service timeout | 30s timeout, close SSE | "Hết thời gian chờ" |

---

## 11. Extensibility — Thêm tool v2

Để thêm `data_query` tool ở v2:
1. Viết `agent-service/src/tools/data_tool.py` với `@tool` decorator
2. Uncomment 1 dòng trong `tools/registry.py`
3. Thêm handler `"type": "data"` vào frontend nếu cần

Graph, API contract, Node.js proxy không cần thay đổi.

---

## 12. Out of Scope (v1)

- Text-to-SQL / Data Lake query
- Incident classification
- Chart generation
- OCR pipeline
- Multi-user session isolation (dùng `thread_id` đơn giản)
- Authentication tại agent-service (Node.js gateway đảm nhiệm)
