from langchain_core.tools import tool


@tool
async def chart_generate(spec: str) -> str:
    """Generate a Recharts JSON chart spec from data. NOT YET IMPLEMENTED."""
    raise NotImplementedError("chart_generate is a v2 stub — not yet implemented")
