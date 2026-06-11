from src.build_database import create_database
from src.planner import RetailQAAgent


EXAMPLES = [
    "帮我找适合健身人群的高蛋白早餐",
    "比较 5L 和 8L 空气炸锅哪个适合三口之家",
    "找 150 元以内的黑色保温杯",
    "图片里像一个大容量银色保温壶，帮我找相似的",
]


def main() -> None:
    create_database()
    agent = RetailQAAgent(use_qwen=False)
    for query in EXAMPLES:
        response = agent.run(query)
        print("\n" + "=" * 80)
        print(f"Query: {query}")
        print(f"Tool: {response.selected_tool}")
        print(f"SKUs: {[p.get('sku_id') for p in response.tool_result.products]}")
        print(response.answer)


if __name__ == "__main__":
    main()

