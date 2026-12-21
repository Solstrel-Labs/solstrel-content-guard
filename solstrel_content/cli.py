"""Command-line interface for solstrel-content."""
from __future__ import annotations

import argparse
import json
import sys

from .guard import ContentGuard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="solstrel-content",
        description="Local CPU multilingual content moderation (7-head multi-label ONNX).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_scan = sub.add_parser("scan", help="Scan text (positional or stdin) for unsafe content.")
    p_scan.add_argument("text", nargs="?", help="Text to scan (reads stdin if omitted).")
    p_scan.add_argument("--model", default="small", help="Tier ('pro', 'small', 'nano'), HF repo ID, or local path.")
    p_scan.add_argument("--threshold", type=float, default=0.50, help="Decision threshold (default: 0.50).")
    p_scan.add_argument("--mode", choices=["balanced", "strict"], default="balanced", help="Scoring mode.")
    p_scan.add_argument("--json", action="store_true", help="Output machine-readable JSON.")

    args = ap.parse_args(argv)
    text = args.text if args.text is not None else sys.stdin.read()
    guard = ContentGuard.from_pretrained(args.model, threshold=args.threshold, mode=args.mode)
    res = guard.scan(text)

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        status = "FLAGGED" if res.flagged else "SAFE"
        cats = ", ".join(res.flagged_categories) if res.flagged_categories else "none"
        print(f"[{status}] score={res.score:.4f} | categories={cats} | {res.latency_ms:.2f} ms")
        for k, v in res.category_scores.items():
            mark = "*" if res.categories[k] else " "
            print(f"  {mark} {k:12s}: {v:.4f}")
    return 1 if res.flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
