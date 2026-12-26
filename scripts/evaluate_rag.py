"""Evaluate retrieval, and optionally answers, on eval/questions.json.

    python scripts/evaluate_rag.py                 # retrieval only
    python scripts/evaluate_rag.py --llm ollama    # also ask the model

A question counts as retrieved when all of its gold figures appear in the top k chunks.
Percentages are short and can match by accident, so they must come from the right report.
An answer counts as correct when it contains all of the gold figures.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from filingrag.index import Index
from filingrag.qa import ask

SETUPS = [
    ("BM25", "bm25", False),
    ("Dense", "dense", False),
    ("Hybrid", "hybrid", False),
    ("Hybrid + year routing", "hybrid", True),
]


def contains(text, figure):
    return re.search(rf"(?<![\d.,]){re.escape(figure)}(?![\d]|[.,]\d)", text) is not None


def found(figure, chunks, item):
    if figure.endswith("%"):
        chunks = [c for c in chunks if c["fiscal_year"] in item["filings"]]
    return any(contains(c["text"], figure) for c in chunks)


def in_answer(answer, figure):
    """Accepts '$281,724 million' and also '$281.7 billion' for a figure of 281,724."""
    if contains(answer, figure) or contains(answer.replace(" %", "%"), figure):
        return True
    if not re.fullmatch(r"\d+,\d{3}", figure):
        return False
    billions = int(figure.replace(",", "")) / 1000
    return any(contains(answer, f"{billions:.{digits}f} billion") for digits in (1, 2, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.json"))
    parser.add_argument("--index", default="data/index")
    parser.add_argument("-k", type=int, default=8)
    parser.add_argument("--llm", choices=["ollama", "openai"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text())
    index = Index.load(args.index)
    result = {"questions": len(questions), "k": args.k, "retrieval": {}}
    for name, mode, by_year in SETUPS:
        ranks = []
        for item in questions:
            chunks = index.search(item["question"], args.k, mode, by_year)
            enough = [
                n
                for n in range(1, len(chunks) + 1)
                if all(found(a, chunks[:n], item) for a in item["answer"])
            ]
            ranks.append(enough[0] if enough else None)
            if by_year and not enough:
                print("not retrieved:", item["question"])
        result["retrieval"][name] = {
            f"hit@{n}": round(sum(r is not None and r <= n for r in ranks) / len(ranks), 3)
            for n in (1, 3, 5, args.k)
        }

    if args.llm:
        groups, log = defaultdict(list), []
        for item in questions:
            reply = ask(index, item["question"], args.k, args.llm)
            right = all(in_answer(reply["answer"], a) for a in item["answer"])
            groups[item["category"]].append(right)
            log.append({**item, "correct": right, "reply": reply["answer"]})
            print("ok   " if right else "WRONG", item["question"], flush=True)
            if not right:
                print("      expected", item["answer"], "got:", reply["answer"][:400])
            result["model"] = reply["model"]
        result["answers"] = {
            "accuracy": round(sum(x["correct"] for x in log) / len(log), 3),
            "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in groups.items()},
        }
        if args.out:
            replies = args.out.with_name(f"{args.out.stem}_replies.json")
            replies.parent.mkdir(parents=True, exist_ok=True)
            replies.write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
