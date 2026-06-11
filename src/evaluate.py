import csv
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

from .build_database import create_database
from .config import DB_PATH, OUTPUT_DIR
from .planner import RetailQAAgent


def ensure_database() -> None:
    if not Path(DB_PATH).exists():
        create_database()


def read_eval_cases() -> Iterable[Dict[str, str]]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM eval_cases ORDER BY case_id").fetchall()
    conn.close()
    for row in rows:
        yield dict(row)


def classify_badcase(case: Dict[str, str], selected_tool: str, retrieved_skus: List[str]) -> str:
    expected_tool = case.get("expected_tool", "")
    expected_sku = case.get("expected_sku", "")
    if expected_tool and selected_tool != expected_tool:
        return "wrong_tool"
    if expected_sku and expected_sku not in retrieved_skus:
        return "retrieval_miss"
    return "pass"


def evaluate() -> None:
    ensure_database()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    agent = RetailQAAgent(use_qwen=False)
    rows: List[Dict[str, object]] = []
    badcase_counter: Counter[str] = Counter()
    risk_counter: Counter[str] = Counter()

    for case in read_eval_cases():
        response = agent.run(case["query"])
        retrieved_skus = [str(product.get("sku_id")) for product in response.tool_result.products]
        badcase_reason = classify_badcase(case, response.selected_tool, retrieved_skus)
        hit_expected_sku = case.get("expected_sku") in retrieved_skus
        tool_correct = case.get("expected_tool") == response.selected_tool
        factuality_score = 1.0 if hit_expected_sku and response.answer else 0.5 if response.answer else 0.0

        if badcase_reason != "pass":
            badcase_counter[badcase_reason] += 1
            risk_counter[case.get("risk_type", "unknown")] += 1

        rows.append(
            {
                "case_id": case.get("case_id"),
                "query": case.get("query"),
                "query_type": case.get("query_type"),
                "expected_tool": case.get("expected_tool"),
                "actual_tool": response.selected_tool,
                "expected_sku": case.get("expected_sku"),
                "retrieved_skus": "|".join(retrieved_skus),
                "hit_expected_sku": hit_expected_sku,
                "tool_correct": tool_correct,
                "factuality_score": factuality_score,
                "badcase_reason": badcase_reason,
                "risk_type": case.get("risk_type"),
            }
        )

    eval_path = OUTPUT_DIR / "eval_results.csv"
    badcase_path = OUTPUT_DIR / "badcase_report.csv"

    write_csv(eval_path, rows)
    write_csv(
        badcase_path,
        [
            {"metric": "total_cases", "value": len(rows)},
            {"metric": "hit_rate", "value": round(sum(r["hit_expected_sku"] for r in rows) / len(rows), 4)},
            {"metric": "tool_accuracy", "value": round(sum(r["tool_correct"] for r in rows) / len(rows), 4)},
            *[
                {"metric": f"badcase_{reason}", "value": count}
                for reason, count in sorted(badcase_counter.items())
            ],
            *[
                {"metric": f"risk_{reason}", "value": count}
                for reason, count in sorted(risk_counter.items())
            ],
        ],
    )

    hit_rate = sum(r["hit_expected_sku"] for r in rows) / len(rows)
    tool_accuracy = sum(r["tool_correct"] for r in rows) / len(rows)
    print(f"Eval cases: {len(rows)}")
    print(f"Hit rate: {hit_rate:.2%}")
    print(f"Tool accuracy: {tool_accuracy:.2%}")
    print(f"Saved: {eval_path}")
    print(f"Saved: {badcase_path}")


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    evaluate()


if __name__ == "__main__":
    main()

