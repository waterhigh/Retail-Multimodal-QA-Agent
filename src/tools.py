from dataclasses import dataclass
from typing import Dict, List

from .config import DEFAULT_TOP_K
from .retriever import ProductRetriever, SearchResult


@dataclass
class ToolResult:
    tool_name: str
    query: str
    products: List[Dict[str, object]]
    scores: List[float]
    sources: List[str]
    metadata: Dict[str, object]


def _to_tool_result(tool_name: str, query: str, results: List[SearchResult], **metadata: object) -> ToolResult:
    return ToolResult(
        tool_name=tool_name,
        query=query,
        products=[result.product for result in results],
        scores=[round(result.score, 4) for result in results],
        sources=[result.source for result in results],
        metadata=metadata,
    )


class RetailTools:
    def __init__(self, retriever: ProductRetriever):
        self.retriever = retriever

    def search_products(self, query: str, top_k: int = DEFAULT_TOP_K) -> ToolResult:
        results = self.retriever.search(query, top_k=top_k)
        return _to_tool_result("search_products", query, results)

    def filter_products(self, query: str, top_k: int = DEFAULT_TOP_K) -> ToolResult:
        results = self.retriever.search(query, top_k=top_k, apply_filters=True)
        return _to_tool_result("filter_products", query, results)

    def image_search(self, image_query: str, top_k: int = DEFAULT_TOP_K) -> ToolResult:
        results = self.retriever.image_search(image_query, top_k=top_k)
        return _to_tool_result("image_search", image_query, results)

    def compare_products(self, query: str, top_k: int = 2) -> ToolResult:
        results = self.retriever.compare_candidates(query, top_k=top_k)
        return _to_tool_result("compare_products", query, results, compare_count=len(results))

