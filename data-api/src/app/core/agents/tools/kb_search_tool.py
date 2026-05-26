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
        if chunks:
            for c in chunks:
                text = c.get("parent_text") or c.get("content") or c.get("text", "")
                if text:
                    parts.append(text)
        elif isinstance(data.get("context"), str):
            parts.append(data["context"])
    return "\n\n---\n\n".join(parts) if parts else "Không tìm thấy thông tin liên quan."
