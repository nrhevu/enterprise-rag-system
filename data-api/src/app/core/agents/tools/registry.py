from app.infrastructure.clients.data_api_client import DataApiClient
from app.core.agents.tools.kb_search_tool import make_kb_search_tool


def get_tools(data_api_client: DataApiClient) -> list:
    tools = [make_kb_search_tool(data_api_client)]
    # tools.append(make_data_tool(data_api_client))   # v2: uncomment
    # tools.append(make_chart_tool())                  # v2: uncomment
    return tools
