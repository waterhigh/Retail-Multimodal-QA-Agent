import json
import urllib.request
from typing import Dict, List, Optional

from .config import QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL, QWEN_OLLAMA_MODEL
from .text_utils import contains_any, safe_json_loads
from .tools import ToolResult


class QwenClient:
    def generate(self, prompt: str) -> Optional[str]:
        if QWEN_BASE_URL and QWEN_API_KEY:
            return self._call_openai_compatible(prompt)
        if QWEN_OLLAMA_MODEL:
            return self._call_ollama(prompt)
        return None

    def _call_openai_compatible(self, prompt: str) -> Optional[str]:
        url = f"{QWEN_BASE_URL}/chat/completions"
        payload = {
            "model": QWEN_MODEL,
            "messages": [
                {"role": "system", "content": "你是一个严谨的零售电商商品问答助手，只能基于证据回答。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {QWEN_API_KEY}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"]
        except Exception as exc:
            return f"[Qwen 调用失败，使用模板回答] {exc}"

    def _call_ollama(self, prompt: str) -> Optional[str]:
        payload = {
            "model": QWEN_OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": "你是一个严谨的零售电商商品问答助手，只能基于证据回答。"},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body.get("message", {}).get("content")
        except Exception as exc:
            return f"[Ollama Qwen 调用失败，使用模板回答] {exc}"


class AnswerGenerator:
    def __init__(self, use_qwen: bool = True):
        self.qwen = QwenClient() if use_qwen else None

    def generate(self, query: str, tool_result: ToolResult) -> str:
        if not tool_result.products:
            return "当前商品库没有找到足够相关的商品。建议补充预算、品类、使用场景或品牌偏好后再查询。"

        if self.qwen:
            prompt = self._build_prompt(query, tool_result)
            qwen_answer = self.qwen.generate(prompt)
            if qwen_answer and not qwen_answer.startswith("["):
                return qwen_answer

        if tool_result.tool_name == "compare_products":
            return self._template_compare(query, tool_result.products)
        return self._template_recommend(query, tool_result)

    def _build_prompt(self, query: str, tool_result: ToolResult) -> str:
        evidence = []
        for product, score in zip(tool_result.products[:5], tool_result.scores[:5]):
            evidence.append(self._product_evidence(product, score))
        return (
            "请基于以下商品证据回答用户问题。不要编造证据中不存在的价格、库存、成分或功效。\n\n"
            f"用户问题：{query}\n"
            f"工具：{tool_result.tool_name}\n"
            f"商品证据：{json.dumps(evidence, ensure_ascii=False, indent=2)}\n\n"
            "回答要求：给出推荐或比较结论，说明依据，并提示必要风险。"
        )

    def _product_evidence(self, product: Dict[str, object], score: float) -> Dict[str, object]:
        return {
            "sku_id": product.get("sku_id"),
            "title": product.get("title"),
            "category": product.get("category"),
            "price": product.get("price"),
            "member_price": product.get("member_price"),
            "inventory": product.get("inventory"),
            "audience": product.get("audience"),
            "description": product.get("description"),
            "attributes": safe_json_loads(product.get("attributes")),
            "tags": product.get("tags"),
            "review_summary": product.get("review_summary"),
            "score": score,
        }

    def _template_recommend(self, query: str, tool_result: ToolResult) -> str:
        lines: List[str] = []
        lines.append(f"根据当前商品库，找到 {len(tool_result.products[:3])} 个较相关的商品：")
        for index, (product, score) in enumerate(zip(tool_result.products[:3], tool_result.scores[:3]), start=1):
            attrs = safe_json_loads(product.get("attributes"))
            member_price = product.get("member_price")
            inventory = product.get("inventory")
            lines.append("")
            lines.append(f"{index}. {product.get('title')}（{product.get('sku_id')}）")
            lines.append(f"   - 会员价：{member_price} 元；库存：{inventory}；匹配分：{score}")
            lines.append(f"   - 推荐依据：{product.get('description')}")
            lines.append(f"   - 标签：{product.get('tags')}")
            allergen = attrs.get("allergen")
            if allergen and contains_any(query, ["过敏", "儿童", "孩子", "乳糖", "坚果", "鱼"]):
                lines.append(f"   - 注意事项：该商品过敏原/风险字段为 {allergen}，需要结合用户情况判断。")
        lines.append("")
        lines.append("说明：以上回答只基于当前模拟商品库。真实业务中的价格、库存和促销需要接入实时系统校验。")
        return "\n".join(lines)

    def _template_compare(self, query: str, products: List[Dict[str, object]]) -> str:
        if len(products) < 2:
            return self._template_recommend(query, ToolResult("search_products", query, products, [], [], {}))

        lines = ["基于当前商品库，比较结果如下："]
        for product in products[:2]:
            attrs = safe_json_loads(product.get("attributes"))
            feature_text = "; ".join(f"{k}={v}" for k, v in attrs.items())
            lines.append("")
            lines.append(f"- {product.get('title')}（{product.get('sku_id')}）")
            lines.append(f"  会员价：{product.get('member_price')} 元；库存：{product.get('inventory')}")
            lines.append(f"  关键属性：{feature_text}")
            lines.append(f"  评论摘要：{product.get('review_summary')}")

        lines.append("")
        if contains_any(query, ["三口之家", "三口", "小家庭"]):
            lines.append("结论：如果是三口之家，优先选择容量适中的款式；大容量款更适合大家庭或聚会，但占用空间更大。")
        elif contains_any(query, ["办公室", "小空间", "便捷"]):
            lines.append("结论：如果强调办公室和小空间，优先选择更紧凑、操作更简单的款式。")
        else:
            lines.append("结论：建议根据预算、容量、使用频率和维护成本继续筛选。")
        return "\n".join(lines)

