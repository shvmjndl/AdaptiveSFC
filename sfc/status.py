"""Summarize one experiment directory from its live logs and saved results."""

import argparse
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "grpo_sfc" / "long_stability"


def summarize(path, root):
    json_path = path.with_suffix(".json")
    saved = json.loads(json_path.read_text()) if json_path.exists() else {}
    evaluations = {e["round"]: e for e in saved.get("evaluations", [])}
    rounds = {r["round"]: r for r in saved.get("rounds", [])}
    error = False
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                if line.startswith('{"round"'):
                    row = json.loads(line)
                    rounds[row["round"]] = row
                elif line.startswith(("initial {", "evaluation {")):
                    row = ast.literal_eval(line.split(" ", 1)[1])
                    evaluations[row["round"]] = row
            except (ValueError, SyntaxError):
                # A running process may still be writing the final line.
                continue
            error |= line.startswith("Traceback")
    target = saved.get("settings", {}).get("steps")
    last = max(rounds, default=0)
    status = (
        "failed" if error else "done" if target and last >= target else "incomplete"
    )
    scores = "  ".join(
        f"r{n}: {e['solves']}/{e['total']}" for n, e in sorted(evaluations.items())
    )
    total_bytes = sum(r.get("shadow_bytes", 0) for r in rounds.values())
    tokens = sum(r.get("tokens", 0) for r in rounds.values())
    payload = (
        f"  {total_bytes / tokens:.2f} bytes/token" if total_bytes and tokens else ""
    )
    print(
        f"{path.relative_to(root).with_suffix('')}  {status}, round {last}  {scores}{payload}".rstrip()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT)
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error(f"Directory not found: {args.directory}")
    paths = {p.with_suffix(".log") for p in args.directory.rglob("seed*.json")}
    paths.update(args.directory.rglob("seed*.log"))
    for path in sorted(paths):
        summarize(path, args.directory)
    if not paths:
        print("No per-run results yet.")
