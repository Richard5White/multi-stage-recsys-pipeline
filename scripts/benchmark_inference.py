#!/usr/bin/env python
"""Label-free warm latency benchmark for FAISS recall and rank inference."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.common import DIR_CKPT, DIR_PROC, DIR_RES, get_device, save_json, seed_everything  # noqa: E402
from recsys.data.torch_data import build_batch, load_processed  # noqa: E402
from recsys.models.rank import DeepFMRanker, DINRanker, ESMM, RankConfig  # noqa: E402
from recsys.recall.index import ANNIndex, recall_overlap  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir", default=str(DIR_PROC))
    p.add_argument("--protocol_config", default=str(DIR_RES / "frozen_protocol.json"))
    p.add_argument("--device", default="auto")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=40)
    p.add_argument("--seed", type=int, default=2024)
    return p.parse_args()


def percentile_report(samples_ms: list[float], batch_size: int) -> dict:
    arr = np.asarray(samples_ms, dtype=np.float64)
    median = float(np.percentile(arr, 50))
    return {
        "batch_size": batch_size,
        "p50_batch_ms": median,
        "p95_batch_ms": float(np.percentile(arr, 95)),
        "p50_per_item_ms": median / batch_size,
        "throughput_per_sec": batch_size * 1000.0 / median,
        "repeats": len(samples_ms),
    }


def load_ranker(kind: str, data, device):
    cfg = RankConfig(
        num_users=data.num_users, num_items=data.num_items,
        num_genres=max(data.num_genres, 1),
        num_gender=int(data.users_df["gender_idx"].max()) + 1,
        num_age=int(data.users_df["age_idx"].max()) + 1,
        num_occ=int(data.users_df["occ_idx"].max()) + 1,
    )
    cls = {"deepfm": DeepFMRanker, "din": DINRanker, "esmm": ESMM}[kind]
    model = cls(cfg).to(device)
    state = torch.load(DIR_CKPT / f"rank_{kind}.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    return model.eval()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    proc = Path(args.proc_dir)
    frozen = json.loads(Path(args.protocol_config).read_text(encoding="utf-8"))
    kind = str(frozen["ranker_model"])
    device = torch.device(args.device) if args.device != "auto" else get_device()
    data = load_processed(proc)

    # Labels are deliberately not loaded. Candidate ids are enough for timing.
    artifact = np.load(proc / "fusion_candidates_valid.npz", allow_pickle=False)
    users = artifact["users"].astype(np.int64)
    candidates = artifact["candidates"].astype(np.int64)
    pair_users = np.repeat(users, candidates.shape[1])
    pair_items = candidates.reshape(-1)
    model = load_ranker(kind, data, device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @torch.no_grad()
    def rank_once(batch_size: int, offset: int):
        start = offset % max(1, len(pair_users) - batch_size + 1)
        batch = build_batch(
            data, pair_users[start:start + batch_size], pair_items[start:start + batch_size],
            device, with_hist=(kind != "deepfm"),
        )
        output = model(batch)
        if isinstance(output, tuple):
            output = output[0]
        return output

    rank_reports = []
    for batch_size in (1, 64, 512, 4096):
        for i in range(args.warmup):
            rank_once(batch_size, i * batch_size)
        sync()
        samples = []
        for i in range(args.repeats):
            sync()
            t0 = time.perf_counter()
            rank_once(batch_size, (i + args.warmup) * batch_size)
            sync()
            samples.append((time.perf_counter() - t0) * 1000.0)
        rank_reports.append(percentile_report(samples, batch_size))

    user_emb = np.ascontiguousarray(np.load(proc / "user_emb.npy"), dtype=np.float32)
    item_emb = np.ascontiguousarray(np.load(proc / "item_emb.npy"), dtype=np.float32)
    indices = {
        "flat": ANNIndex(item_emb, metric="ip").build_flat(),
        "ivf100_probe10": ANNIndex(item_emb, metric="ip").build_ivf(100, 10),
        "hnsw32_ef64": ANNIndex(item_emb, metric="ip").build_hnsw(32, 64),
    }
    flat_ids = indices["flat"].search(user_emb[:512], 50)[1]
    ann_reports = []
    for name, index in indices.items():
        overlap = recall_overlap(index.search(user_emb[:512], 50)[1], flat_ids)
        for batch_size in (1, 64, 512, 2048):
            queries = user_emb[:min(batch_size, len(user_emb))]
            for _ in range(args.warmup):
                index.search(queries, 50)
            samples = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                index.search(queries, 50)
                samples.append((time.perf_counter() - t0) * 1000.0)
            report = percentile_report(samples, len(queries))
            report.update({"index": name, "recall_vs_flat_at_50": float(overlap)})
            ann_reports.append(report)

    output = {
        "protocol": "label-free-warm-latency-v1",
        "labels_accessed": 0,
        "ranker_model": kind,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "warmup": args.warmup,
        "rank_inference": rank_reports,
        "faiss_retrieval": ann_reports,
    }
    save_json(output, DIR_RES / "inference_benchmark.json")
    print("INFERENCE_BENCHMARK=" + json.dumps(output, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
