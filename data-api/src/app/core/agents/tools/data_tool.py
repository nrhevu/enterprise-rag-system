from langchain_core.tools import tool


@tool
async def data_query(sql: str) -> str:
    """Query operational data via REST API (read-only). NOT YET IMPLEMENTED."""
    raise NotImplementedError("data_query is a v2 stub — not yet implemented")
