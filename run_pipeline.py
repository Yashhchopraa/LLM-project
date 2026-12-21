"""Query the sample PDF or run the source-page retrieval evaluation."""

import argparse
import json

from pipeline import ROOT, SAMPLE_PDF, create_retriever


def evaluate(retriever, k):
    cases = json.loads((ROOT / "data" / "source-page-eval.json").read_text(encoding="utf-8"))
    hits_at_1 = hits_at_k = 0
    for case in cases:
        pages = [p.page for p in retriever.search(case["question"], k=k)]
        expected = case["page"]
        hit = expected in pages
        hits_at_1 += bool(pages and pages[0] == expected)
        hits_at_k += hit
        print(f"{'PASS' if hit else 'MISS'} {case['id']} | expected {expected} | retrieved {pages} | {case['question']}")
    print(f"Hit@1: {hits_at_1}/{len(cases)} | Hit@{k}: {hits_at_k}/{len(cases)}")
    return 0 if hits_at_k == len(cases) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--query", help="Show matching pages and their text.")
    action.add_argument("--evaluate", action="store_true", help="Check 10 expected sample source pages.")
    parser.add_argument("--k", type=int, default=3, help="Number of passages to retrieve (default: 3).")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    if args.query is not None and not args.query.strip():
        parser.error("--query must not be blank")
    retriever = create_retriever(SAMPLE_PDF)
    if args.evaluate:
        return evaluate(retriever, args.k)
    for passage in retriever.search(args.query, k=args.k):
        print(f"Page {passage.page}: {passage.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
