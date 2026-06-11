import argparse
from pathlib import Path

from .build_database import create_database
from .config import DB_PATH, DEFAULT_TOP_K
from .planner import RetailQAAgent


def ensure_database() -> None:
    if not Path(DB_PATH).exists():
        create_database()


def print_response(response, show_plan: bool = True) -> None:
    print("\n=== Selected Tool ===")
    print(response.selected_tool)

    if show_plan:
        print("\n=== Plan ===")
        for step in response.plan:
            print(f"- {step}")

    print("\n=== Retrieved Products ===")
    for product, score, source in zip(
        response.tool_result.products,
        response.tool_result.scores,
        response.tool_result.sources,
    ):
        print(
            f"- {product.get('sku_id')} | {product.get('title')} | "
            f"member_price={product.get('member_price')} | score={score} | source={source}"
        )

    print("\n=== Answer ===")
    print(response.answer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retail multimodal QA Agent demo")
    parser.add_argument("--query", "-q", required=True, help="User query")
    parser.add_argument("--image-query", default="", help="Image caption or visual description")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--no-qwen", action="store_true", help="Disable Qwen adapter and use template answer")
    parser.add_argument("--no-plan", action="store_true", help="Hide plan steps")
    parser.add_argument("--rebuild-db", action="store_true", help="Rebuild SQLite database before running")
    args = parser.parse_args()

    if args.rebuild_db:
        create_database()
    else:
        ensure_database()

    agent = RetailQAAgent(use_qwen=not args.no_qwen)
    response = agent.run(args.query, image_query=args.image_query, top_k=args.top_k)
    print_response(response, show_plan=not args.no_plan)


if __name__ == "__main__":
    main()

