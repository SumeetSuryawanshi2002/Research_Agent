from typing import Optional, Literal
from smolagents import Tool
from .ods_agent import OpenDeepSearchAgent
import os
from dotenv import load_dotenv

load_dotenv()

class OpenDeepSearchTool(Tool):
    name = "web_search"
    description = """
    Performs web search based on your query (think a Google search) then returns the final answer that is processed by an llm."""
    inputs = {
        "query": {
            "type": "string",
            "description": "The search query to perform",
        },
    }
    output_type = "string"

    def __init__(
        self,
        model_name: Optional[str] = None,
        reranker: Optional[str] = None,
        search_provider: Optional[Literal["serper", "searxng"]] = None,
    ):
        super().__init__()
        self.search_model_name = model_name  # LiteLLM model name
        # Reranker: ODS_RERANKER env (ollama | infinity | jina); default Ollama embeddings (no extra service).
        self.reranker = reranker or os.getenv("ODS_RERANKER", "ollama")
        # Provider precedence: explicit arg > SEARCH_PROVIDER env > SearXNG if configured > Serper
        if search_provider is None:
            search_provider = os.getenv("SEARCH_PROVIDER") or ("searxng" if os.getenv("SEARXNG_INSTANCE_URL") else "serper")
        self.search_provider = search_provider
        self.serper_api_key = os.getenv("SERPER_API_KEY")
        self.searxng_instance_url = os.getenv("SEARXNG_INSTANCE_URL")
        self.searxng_api_key = os.getenv("SEARXNG_API_KEY")
        self.search_tool = None
        self.setup()

    @property
    def configured(self) -> bool:
        """True when the chosen provider has what it needs (no network call)."""
        if self.search_provider == "searxng":
            return bool(self.searxng_instance_url)
        return bool(self.serper_api_key)

    def unavailable_reason(self) -> str:
        if self.search_provider == "searxng":
            return "SEARXNG_INSTANCE_URL is not set"
        return "SERPER_API_KEY is not set (set SEARXNG_INSTANCE_URL to use a self-hosted SearXNG instead)"

    def forward(self, query: str):
        if self.search_tool is None:
            self._build()
        if self.search_tool is None:
            return (
                f"Web search is unavailable in this deployment: {self.unavailable_reason()}. "
                "Continue with your own knowledge and the literature/arXiv tools instead."
            )
        answer = self.search_tool.ask_sync(query, max_sources=2, pro_mode=True)
        return answer

    def setup(self):
        # Lazy: building the agent requires a configured search backend. Agents must still be
        # constructible on a machine with no search service, so defer to the first call.
        if self.configured:
            self._build()

    def _build(self):
        if not self.configured:
            return
        self.search_tool = OpenDeepSearchAgent(
            self.search_model_name,
            reranker=self.reranker,
            search_provider=self.search_provider,
            serper_api_key=self.serper_api_key,
            searxng_instance_url=self.searxng_instance_url,
            searxng_api_key=self.searxng_api_key
        )
