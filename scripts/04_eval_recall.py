#!/usr/bin/env python
"""Protocol-safe recall evaluation and candidate generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.common import DIR_PROC, DIR_RES, get_logger, save_json, timer  # noqa: E402
from recsys.data.torch_data import load_processed  # noqa: E402
from recsys.eval.metrics import evaluate_topk  # noqa: E402
from recsys.recall.collaborative import ItemCF, PopularityRecall, merge_multi_way  # noqa: E402
from recsys.recall.index import ANNIndex, benchmark  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir", default=str(DIR_PROC))
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--mode", choices=["select", "final"], default="select")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--fusion_topn", type=int, default=200)
    p.add_argument("--protocol_config", default=str(DIR_RES / "frozen_protocol.json"))
    p.add_argument("--skip_ann_benchmark", action="store_true")
    return p.parse_args()


def file_fingerprint(*paths: Path) -> str:
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()[:16]


def main() -> None:
    args = parse_args()
    if (args.mode, args.split) not in {("select", "valid"), ("final", "test")}:
        raise ValueError("select must use valid; final must use test")

    logger = get_logger(f"recall_{args.mode}")
    proc = Path(args.proc_dir)
    protocol_path = Path(args.protocol_config)
    data = load_processed(proc)
    user_emb = np.load(proc / "user_emb.npy")
    item_emb = np.load(proc / "item_emb.npy")
    pair_path = proc / f"{args.split}_pairs.csv"
    pairs = pd.read_csv(pair_path)
    fingerprint = file_fingerprint(proc / "interactions.csv", pair_path)

    train_all = data.interactions[data.interactions["split_tag"] == "train"]
    train_pos = train_all[train_all["rating"] >= 4]
    gt = {int(r.user_idx): [int(r.item_idx)] for _, r in pairs.iterrows()}
    seen = {int(u): set(g["item_idx"].tolist()) for u, g in train_all.groupby("user_idx")}

    hot = PopularityRecall.from_interactions(train_pos, data.num_items, half_life_days=30.0)
    icf = ItemCF(data.num_items, top_k_sim=100, half_life_days=180.0).fit(train_pos)
    hist_map = {int(u): list(data.seq_mat[u][data.seq_mat[u] >= 0].numpy()) for u in gt}
    search_n = max(args.topk, args.fusion_topn) * 3
    index = ANNIndex(item_emb, metric="ip").build_flat()
    _, flat_ids = index.search_flat(np.ascontiguousarray(user_emb, dtype=np.float32), search_n)

    channel_preds: dict[str, dict[int, list[int]]] = {"hot": {}, "itemcf": {}, "two_tower": {}}
    for u in gt:
        channel_preds["hot"][u] = hot.recall(args.fusion_topn, exclude=seen.get(u, []))
        channel_preds["itemcf"][u] = [
            i for i in icf.recall(hist_map.get(u, []), topn=args.fusion_topn)
            if i not in seen.get(u, set())
        ][: args.fusion_topn]
        channel_preds["two_tower"][u] = [
            int(i) for i in flat_ids[u] if i not in seen.get(u, set())
        ][: args.fusion_topn]

    channel_results = {
        name: evaluate_topk(gt, pred, ks=(10, 20, 50))
        for name, pred in channel_preds.items()
    }

    if args.mode == "select":
        best_score, best_weights, fusion_pred = -1.0, None, None
        for hw, iw, tw in product((0.0, 0.3, 0.6, 1.0), (0.5, 1.0, 1.5), (0.5, 1.0, 1.5)):
            weights = {"hot": hw, "itemcf": iw, "two_tower": tw}
            pred = {
                u: merge_multi_way(
                    {name: channel_preds[name][u] for name in channel_preds}, weights,
                    topn=args.fusion_topn,
                )
                for u in gt
            }
            score = evaluate_topk(gt, pred, ks=(50,))["recall@50"]
            if score > best_score:
                best_score, best_weights, fusion_pred = score, weights, pred
        assert best_weights is not None and fusion_pred is not None
        frozen = {
            "protocol": "validation-select-then-single-final-v1",
            "validation_fingerprint": fingerprint,
            "recall_weights": best_weights,
            "recall_selection_metric": "Recall@50",
            "fusion_topn": args.fusion_topn,
            "test_accesses": 0,
        }
        protocol_path.parent.mkdir(parents=True, exist_ok=True)
        protocol_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    else:
        if not protocol_path.is_file():
            raise FileNotFoundError("Frozen validation config is required for final mode")
        frozen = json.loads(protocol_path.read_text(encoding="utf-8"))
        weights = frozen["recall_weights"]
        fusion_pred = {
            u: merge_multi_way(
                {name: channel_preds[name][u] for name in channel_preds}, weights,
                topn=int(frozen["fusion_topn"]),
            )
            for u in gt
        }

    fusion_metrics = evaluate_topk(gt, fusion_pred, ks=(10, 20, 50))
    users = np.asarray(sorted(gt), dtype=np.int64)
    candidates = np.asarray([fusion_pred[int(u)] for u in users], dtype=np.int64)
    ground_truth = np.asarray([gt[int(u)][0] for u in users], dtype=np.int64)
    artifact = proc / f"fusion_candidates_{args.split}.npz"
    np.savez_compressed(
        artifact, users=users, candidates=candidates, ground_truth=ground_truth,
        split=np.asarray(args.split), fingerprint=np.asarray(fingerprint),
    )

    ann_bench = {}
    if not args.skip_ann_benchmark:
        for name, builder in [
            ("Flat", lambda idx: idx.build_flat()),
            ("IVF100_probe10", lambda idx: idx.build_ivf(nlist=100, nprobe=10)),
            ("HNSW32_ef64", lambda idx: idx.build_hnsw(m=32, ef_search=64)),
        ]:
            idx = ANNIndex(item_emb, metric="ip")
            builder(idx)
            with timer(f"{name} benchmark", None):
                ann_bench[name] = benchmark(
                    idx, np.ascontiguousarray(user_emb, dtype=np.float32), args.topk
                )

    out = {
        "mode": args.mode, "split": args.split, "dataset_fingerprint": fingerprint,
        "test_accesses": 1 if args.mode == "final" else 0,
        "channel_metrics": channel_results, "fusion_metrics": fusion_metrics,
        "recall_weights": frozen["recall_weights"], "candidate_artifact": str(artifact),
        "ann_benchmark": ann_bench,
    }
    save_json(out, DIR_RES / f"recall_{args.split}.json")
    print("PROTOCOL_RECALL=" + json.dumps(out, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
