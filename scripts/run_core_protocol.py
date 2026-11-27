#!/usr/bin/env python
"""Run the resume-grade core pipeline with a sealed final-test stage."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(label: str, argv: list[str], log) -> None:
    started = time.perf_counter()
    print(f"PIPELINE_START={label}", flush=True)
    proc = subprocess.run([PY, *argv], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise SystemExit(f"{label} failed with exit code {proc.returncode}")
    print(f"PIPELINE_DONE={label};seconds={time.perf_counter() - started:.2f}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--epochs_tt", type=int, default=8)
    p.add_argument("--epochs_rank", type=int, default=4)
    p.add_argument("--download_data", action="store_true")
    p.add_argument("--skip_tests", action="store_true")
    args = p.parse_args()

    raw = ROOT / "data" / "raw"
    required = [raw / x for x in ("ratings.dat", "movies.dat", "users.dat")]
    if not all(x.is_file() for x in required):
        if args.download_data:
            subprocess.run([PY, "scripts/download_ml1m.py"], cwd=ROOT, check=True)
        else:
            raise SystemExit("MovieLens-1M is missing; run scripts/download_ml1m.py first")

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    receipt = results / f"protocol_receipt_seed{args.seed}.json"
    if receipt.exists():
        raise SystemExit(f"Refusing to overwrite completed receipt: {receipt}")
    log_path = ROOT / "logs" / f"core_protocol_seed{args.seed}.log"
    frozen = results / "frozen_protocol.json"

    with log_path.open("w", encoding="utf-8") as log:
        run("prepare", ["scripts/01_prepare_data.py", "--seed", str(args.seed)], log)
        run("two_tower", ["scripts/03_train_two_tower.py", "--epochs", str(args.epochs_tt),
                          "--seed", str(args.seed), "--no_content"], log)
        run("rank", ["scripts/05_train_rank.py", "--model", "all", "--epochs",
                      str(args.epochs_rank), "--seed", str(args.seed)], log)
        run("recall_validation", ["scripts/04_eval_recall.py", "--mode", "select",
                                   "--split", "valid", "--protocol_config", str(frozen)], log)
        run("funnel_validation", ["scripts/06_eval_funnel.py", "--mode", "select",
                                   "--split", "valid", "--protocol_config", str(frozen),
                                   "--seed", str(args.seed)], log)

        frozen_hash = sha256(frozen)
        print(f"PROTOCOL_FROZEN_SHA256={frozen_hash}", flush=True)

        # No parameter-changing stage is permitted below this line.
        run("recall_final", ["scripts/04_eval_recall.py", "--mode", "final", "--split", "test",
                              "--protocol_config", str(frozen), "--skip_ann_benchmark"], log)
        if sha256(frozen) != frozen_hash:
            raise RuntimeError("Frozen protocol changed during final evaluation")
        run("funnel_final", ["scripts/06_eval_funnel.py", "--mode", "final", "--split", "test",
                              "--protocol_config", str(frozen), "--seed", str(args.seed)], log)
        if not args.skip_tests:
            run("tests", ["-m", "pytest", "tests", "-q"], log)

    recall = json.loads((results / "recall_test.json").read_text(encoding="utf-8"))
    funnel = json.loads((results / "funnel_test.json").read_text(encoding="utf-8"))
    final_receipt = {
        "status": "completed", "seed": args.seed,
        "protocol": "validation-select-then-single-final-v1",
        "frozen_config_sha256": sha256(frozen),
        "final_test_accesses": recall["test_accesses"] + funnel["test_accesses"],
        "candidate_ground_truth_injections": funnel["candidate_ground_truth_injections"],
        "recall_metrics": recall["fusion_metrics"],
        "funnel_metrics": funnel["table"],
        "log": str(log_path),
    }
    if final_receipt["final_test_accesses"] != 1:
        raise RuntimeError("Final test access invariant violated")
    if final_receipt["candidate_ground_truth_injections"] != 0:
        raise RuntimeError("Ground-truth candidate injection detected")
    receipt.write_text(json.dumps(final_receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PROTOCOL_COMPLETE=" + json.dumps(final_receipt, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
