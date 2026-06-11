from dataclasses import dataclass
from typing import Dict, List, Optional

from .answer_generator import AnswerGenerator
from .config import DEFAULT_TOP_K
from .retriever import ProductRetriever
from .text_utils import contains_any, parse_max_price
from .tools import RetailTools, ToolResult


@dataclass
class AgentResponse:
    query: str
    selected_tool: str
    plan: List[str]
    answer: str
    tool_result: ToolResult

    def to_dict(self) -> Dict[str, object]:
        return {
            "query": self.query,
            "selected_tool": self.selected_tool,
            "plan": self.plan,
            "answer": self.answer,
            "retrieved_skus": [product.get("sku_id") for product in self.tool_result.products],
            "scores": self.tool_result.scores,
            "sources": self.tool_result.sources,
        }


class RetailQAAgent:
    def __init__(self, retriever: Optional[ProductRetriever] = None, use_qwen: bool = True):
        self.retriever = retriever or ProductRetriever()
        self.tools = RetailTools(self.retriever)
        self.answer_generator = AnswerGenerator(use_qwen=use_qwen)

    def run(self, query: str, image_query: str = "", top_k: int = DEFAULT_TOP_K) -> AgentResponse:
        selected_tool, plan = self.plan(query, image_query=image_query)
        if selected_tool == "image_search":
            tool_input = image_query or query
            tool_result = self.tools.image_search(tool_input, top_k=top_k)
        elif selected_tool == "compare_products":
            tool_result = self.tools.compare_products(query)
        elif selected_tool == "filter_products":
            tool_result = self.tools.filter_products(query, top_k=top_k)
        else:
            tool_result = self.tools.search_products(query, top_k=top_k)

        answer = self.answer_generator.generate(query, tool_result)
        return AgentResponse(
            query=query,
            selected_tool=selected_tool,
            plan=plan,
            answer=answer,
            tool_result=tool_result,
        )

    def plan(self, query: str, image_query: str = "") -> tuple[str, List[str]]:
        plan = ["Input Parser: 读取用户 query 和可选图片描述"]

        if image_query or contains_any(query, ["图片", "图里", "图像", "相似", "类似这张", "像一个"]):
            plan.extend(
                [
                    "Intent Analyzer: 识别为图片/相似商品搜索",
                    "Tool Planner: 调用 image_search",
                    "Evidence Builder: 将相似商品转成可引用证据",
                    "Answer Generator: 基于证据生成回答",
                ]
            )
            return "image_search", plan

        if contains_any(query, ["比较", "对比", "区别", "哪个更", "哪款更"]):
            plan.extend(
                [
                    "Intent Analyzer: 识别为商品比较",
                    "Tool Planner: 调用 compare_products",
                    "Evidence Builder: 抽取价格、容量、场景、评论等比较证据",
                    "Answer Generator: 输出比较结论",
                ]
            )
            return "compare_products", plan

        if parse_max_price(query) is not None or contains_any(query, ["以内", "不超过", "低于", "库存", "黑色", "银色"]):
            plan.extend(
                [
                    "Intent Analyzer: 识别为带结构化约束的商品搜索",
                    "Tool Planner: 调用 filter_products",
                    "Evidence Builder: 保留满足价格/颜色/人群等约束的商品",
                    "Answer Generator: 输出推荐和证据",
                ]
            )
            return "filter_products", plan

        plan.extend(
            [
                "Intent Analyzer: 识别为普通商品问答/推荐",
                "Tool Planner: 调用 search_products",
                "Evidence Builder: 汇总召回商品证据",
                "Answer Generator: 输出推荐和风险提示",
            ]
        )
        return "search_products", plan

