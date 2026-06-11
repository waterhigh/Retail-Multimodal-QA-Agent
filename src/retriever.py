import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .config import DB_PATH, DEFAULT_TOP_K
from .embedding import EmbeddingBackend, cosine_similarity, get_embedding_backend
from .text_utils import contains_any, join_fields, keyword_overlap, parse_max_price, safe_json_loads


@dataclass
class SearchResult:
    product: Dict[str, object]
    score: float
    source: str


class ProductRetriever:
    def __init__(self, db_path: Path = DB_PATH, backend: Optional[EmbeddingBackend] = None):
        self.db_path = db_path
        self.backend = backend or get_embedding_backend()
        self.products = self._load_products()
        self.product_texts = [self._product_text(product) for product in self.products]
        self.image_texts = [self._image_text(product) for product in self.products]
        self.product_vectors = self.backend.encode_texts(self.product_texts)
        self.image_vectors = self.backend.encode_texts(self.image_texts)

    def _load_products(self) -> List[Dict[str, object]]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM products").fetchall()
        conn.close()
        products: List[Dict[str, object]] = []
        for row in rows:
            item = dict(row)
            item["price"] = float(item.get("price") or 0)
            item["member_price"] = float(item.get("member_price") or 0)
            item["attributes_dict"] = safe_json_loads(item.get("attributes"))
            products.append(item)
        return products

    def get_by_sku(self, sku_id: str) -> Optional[Dict[str, object]]:
        for product in self.products:
            if product["sku_id"] == sku_id:
                return product
        return None

    def _product_text(self, product: Dict[str, object]) -> str:
        return join_fields(
            [
                product.get("title"),
                product.get("category"),
                product.get("brand"),
                product.get("audience"),
                product.get("description"),
                product.get("attributes"),
                product.get("tags"),
                product.get("image_caption"),
                product.get("review_summary"),
            ]
        )

    def _image_text(self, product: Dict[str, object]) -> str:
        return join_fields(
            [
                product.get("title"),
                product.get("category"),
                product.get("tags"),
                product.get("image_caption"),
            ]
        )

    def search(self, query: str, top_k: int = DEFAULT_TOP_K, apply_filters: bool = True) -> List[SearchResult]:
        query_vector = self.backend.encode_texts([query])[0]
        constraints = self._parse_constraints(query) if apply_filters else {}
        scored: List[SearchResult] = []

        for product, vector, text in zip(self.products, self.product_vectors, self.product_texts):
            if apply_filters and not self._passes_constraints(product, constraints):
                continue
            dense_score = cosine_similarity(query_vector, vector)
            lexical_score = keyword_overlap(query, text)
            score = 0.75 * dense_score + 0.25 * lexical_score
            scored.append(SearchResult(product=product, score=score, source="text"))

        scored.sort(key=lambda item: item.score, reverse=True)
        if not scored and apply_filters:
            return self.search(query, top_k=top_k, apply_filters=False)
        return scored[:top_k]

    def image_search(self, image_query: str, top_k: int = DEFAULT_TOP_K) -> List[SearchResult]:
        query_vector = self.backend.encode_texts([image_query])[0]
        scored: List[SearchResult] = []
        for product, vector, image_text in zip(self.products, self.image_vectors, self.image_texts):
            dense_score = cosine_similarity(query_vector, vector)
            lexical_score = keyword_overlap(image_query, image_text)
            score = 0.8 * dense_score + 0.2 * lexical_score
            scored.append(SearchResult(product=product, score=score, source="image"))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def compare_candidates(self, query: str, top_k: int = 2) -> List[SearchResult]:
        results = self.search(query, top_k=max(6, top_k), apply_filters=False)
        if not results:
            return []
        preferred_category = results[0].product.get("category")
        same_category = [r for r in results if r.product.get("category") == preferred_category]
        return same_category[:top_k] if len(same_category) >= top_k else results[:top_k]

    def _parse_constraints(self, query: str) -> Dict[str, object]:
        constraints: Dict[str, object] = {}
        max_price = parse_max_price(query)
        if max_price is not None:
            constraints["max_price"] = max_price
        if contains_any(query, ["黑色", "black"]):
            constraints["color"] = "黑色"
        if contains_any(query, ["银色", "silver"]):
            constraints["color"] = "银色"
        if contains_any(query, ["儿童", "孩子", "小孩"]):
            constraints["audience"] = "儿童"
        if contains_any(query, ["健身", "高蛋白", "减脂"]):
            constraints["audience"] = "健身"
        return constraints

    def _passes_constraints(self, product: Dict[str, object], constraints: Dict[str, object]) -> bool:
        if not constraints:
            return True
        text = self._product_text(product)
        if "max_price" in constraints:
            price = float(product.get("member_price") or product.get("price") or 0)
            if price > float(constraints["max_price"]):
                return False
        color = constraints.get("color")
        if color and color not in text:
            return False
        audience = constraints.get("audience")
        if audience and audience not in text:
            return False
        return True

