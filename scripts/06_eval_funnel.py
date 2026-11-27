#!/usr/bin/env python
"""Protocol-safe recall -> ranking -> diversity funnel evaluation.

Ground-truth items are never inserted into candidates. Validation chooses the
MMR lambda; final evaluation can only consume that frozen choice.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recsys.common import DIR_CKPT, DIR_PROC, DIR_RES, get_device, save_json, seed_everything  # noqa: E402
from recsys.data.torch_data import build_batch, load_processed  # noqa: E402
from recsys.eval.metrics import coverage, evaluate_topk, intra_list_diversity, novelty  # noqa: E402
from recsys.models.rank import DeepFMRanker, DINRanker, ESMM, RankConfig  # noqa: E402
from recsys.rerank.mmr import cosine_sim_fn, mmr_rerank  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--proc_dir", default=str(DIR_PROC))
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--mode", choices=["select", "final"], default="select")
    p.add_argument("--protocol_config", default=str(DIR_RES / "frozen_protocol.json"))
    p.add_argument("--cand_topn", type=int, default=80)
    p.add_argument("--topn", type=int, default=10)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_rank_model(kind: str, data, device):
    cfg = RankConfig(
        num_users=data.num_users, num_items=data.num_items,
        num_genres=max(data.num_genres, 1),
        num_gender=int(data.users_df["gender_idx"].max()) + 1,
        num_age=int(data.users_df["age_idx"].max()) + 1,
        num_occ=int(data.users_df["occ_idx"].max()) + 1,
    )
    model = {"deepfm": DeepFMRanker, "din": DINRanker, "esmm": ESMM}[kind](cfg).to(device)
    state = torch.load(DIR_CKPT / f"rank_{kind}.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


@torch.no_grad()
def score_candidates(model, data, users, cands, device, kind, batch_size=8192):
    flat_u = np.repeat(users, [len(x) for x in cands]).astype(np.int64)
    flat_i = np.concatenate(cands).astype(np.int64)
    preds = []
    for i in range(0, len(flat_u), batch_size):
        batch = build_batch(
            data, flat_u[i:i + batch_size], flat_i[i:i + batch_size], device,
            with_hist=(kind != "deepfm"),
        )
        out = model(batch)
        if isinstance(out, tuple):
            out = out[0]
        preds.append(out.detach().cpu().numpy())
    return np.concatenate(preds)


def main() -> None:
    args = parse_args()
    if (args.mode, args.split) not in {("select", "valid"), ("final", "test")}:
        raise ValueError("select must use valid; final must use test")
    seed_everything(args.seed)
    device = torch.device(args.device) if args.device != "auto" else get_device()
    proc = Path(args.proc_dir)
    data = load_processed(proc)
    protocol_path = Path(args.protocol_config)
    if not protocol_path.is_file():
        raise FileNotFoundError("Recall validation must create frozen_protocol.json first")
    frozen = json.loads(protocol_path.read_text(encoding="utf-8"))

    artifact_path = proc / f"fusion_candidates_{args.split}.npz"
    artifact = np.load(artifact_path, allow_pickle=False)
    users = artifact["users"].astype(np.int64)
    ground_truth = artifact["ground_truth"].astype(np.int64)
    cand_matrix = artifact["candidates"].astype(np.int64)
    cand_list = [row[:args.cand_topn].tolist() for row in cand_matrix]
    gt_map = {int(u): int(g) for u, g in zip(users, ground_truth)}
    u2gt = {u: [g] for u, g in gt_map.items()}

    # This is the honest ceiling. Missed targets stay missed.
    recall_hits = sum(gt_map[int(u)] in cand_list[i] for i, u in enumerate(users))
    recall_ceiling = recall_hits / len(users)

    rows, latency, preds_by_model, raw_metrics = [], {}, {}, {}
    for kind in ("deepfm", "din", "esmm"):
        model = load_rank_model(kind, data, device)
        t0 = time.perf_counter()
        scores = score_candidates(model, data, users, cand_list, device, kind)
        latency[kind] = (time.perf_counter() - t0) * 1000 / len(users)
        u2score, start = {}, 0
        for u, cs in zip(users, cand_list):
            u2score[int(u)] = dict(zip(cs, scores[start:start + len(cs)]))
            start += len(cs)
        preds_by_model[kind] = u2score
        pred = {
            int(u): sorted(cs, key=lambda c: -u2score[int(u)][c])[:args.topn]
            for u, cs in zip(users, cand_list)
        }
        metrics = evaluate_topk(u2gt, pred, ks=(5, 10))
        raw_metrics[kind] = metrics
        rows.append({"stage": kind, **metrics, "latency_ms_per_user": latency[kind]})

    genre_map = {int(r.item_idx): json.loads(r.genre_ids) for _, r in data.items_df.iterrows()}
    content_path = proc / "content" / "content_emb.npy"
    if content_path.is_file():
        diversity_emb = np.load(content_path)
    else:
        # Core resume pipeline has no external language-model dependency.  A
        # deterministic genre multi-hot vector is sufficient for MMR.
        diversity_emb = np.zeros((data.num_items, max(data.num_genres, 1)), dtype=np.float32)
        for item, genres in genre_map.items():
            for genre in genres:
                if 0 <= int(genre) < diversity_emb.shape[1]:
                    diversity_emb[item, int(genre)] = 1.0
    sim_fn = cosine_sim_fn(diversity_emb)
    pop = {int(i): int(c) for i, c in enumerate(data.item_counts)}

    def blended_scores(kind: str, alpha: float):
        """Fuse per-user rank percentiles with the frozen RRF candidate order."""
        result = {}
        for u, cs in zip(users, cand_list):
            uid = int(u)
            n = len(cs)
            raw = np.asarray([preds_by_model[kind][uid][c] for c in cs], dtype=np.float64)
            order = np.argsort(-raw, kind="mergesort")
            rank_score = np.empty(n, dtype=np.float64)
            rank_score[order] = np.linspace(1.0, 0.0, n)
            recall_score = 1.0 / np.log2(np.arange(n, dtype=np.float64) + 2.0)
            recall_score = (recall_score - recall_score.min()) / (
                recall_score.max() - recall_score.min() + 1e-12
            )
            fused = alpha * rank_score + (1.0 - alpha) * recall_score
            result[uid] = {int(c): float(s) for c, s in zip(cs, fused)}
        return result

    def evaluate_scores(scores):
        pred = {
            int(u): sorted(cs, key=lambda c: -scores[int(u)][c])[:args.topn]
            for u, cs in zip(users, cand_list)
        }
        return pred, evaluate_topk(u2gt, pred, ks=(5, 10))

    def evaluate_lambda(scores, lam: float):
        pred = {}
        for u, cs in zip(users, cand_list):
            uid = int(u)
            ranked = sorted(cs, key=lambda c: -scores[uid][c])[:40]
            pred[uid] = mmr_rerank(
                ranked, scores[uid], sim_fn,
                topn=args.topn, lambda_div=lam,
            )
        m = evaluate_topk(u2gt, pred, ks=(10,))
        return pred, m

    if args.mode == "select":
        selected_ranker = max(
            raw_metrics, key=lambda name: (
                raw_metrics[name]["ndcg@10"], raw_metrics[name]["recall@10"]
            )
        )
        blend_trials = []
        for alpha in np.linspace(0.0, 1.0, 11):
            scores = blended_scores(selected_ranker, float(alpha))
            pred, metrics = evaluate_scores(scores)
            blend_trials.append((
                metrics["ndcg@10"], metrics["recall@10"], -float(alpha),
                float(alpha), scores, pred, metrics,
            ))
        _, _, _, selected_alpha, selected_scores, blend_pred, blend_metrics = max(
            blend_trials, key=lambda x: x[:3]
        )
        lambda_trials = []
        for lam in (1.0, 0.9, 0.7, 0.5):
            pred, metrics = evaluate_lambda(selected_scores, lam)
            lambda_trials.append((metrics["ndcg@10"], metrics["recall@10"], lam, pred, metrics))
        _, _, selected_lambda, final_pred, final_metrics = max(
            lambda_trials, key=lambda x: x[:2]
        )
        frozen["ranker_model"] = selected_ranker
        frozen["score_blend_alpha"] = selected_alpha
        frozen["score_blend_selection_metric"] = "NDCG@10"
        frozen["mmr_lambda"] = selected_lambda
        frozen["mmr_selection_metric"] = "NDCG@10"
        protocol_path.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    else:
        required = {"ranker_model", "score_blend_alpha", "mmr_lambda"}
        if not required.issubset(frozen):
            raise ValueError("Frozen validation config has no calibrated blend")
        selected_ranker = str(frozen["ranker_model"])
        selected_alpha = float(frozen["score_blend_alpha"])
        selected_scores = blended_scores(selected_ranker, selected_alpha)
        blend_pred, blend_metrics = evaluate_scores(selected_scores)
        selected_lambda = float(frozen["mmr_lambda"])
        final_pred, final_metrics = evaluate_lambda(selected_scores, selected_lambda)

    rows.append({
        "stage": f"{selected_ranker}_calibrated_blend",
        "alpha": selected_alpha,
        **blend_metrics,
    })
    rows.append({
        "stage": f"{selected_ranker}_blend_mmr_{selected_lambda}", **final_metrics,
        "alpha": selected_alpha,
        "coverage": coverage(final_pred.values(), data.num_items),
        "ild": float(np.mean([intra_list_diversity(v, genre_map) for v in final_pred.values()])),
        "novelty": novelty(final_pred.values(), pop),
    })
    out = {
        "protocol": frozen["protocol"], "mode": args.mode, "split": args.split,
        "candidate_ground_truth_injections": 0,
        # The test labels were opened exactly once by step 04 and sealed into
        # the candidate artifact.  This stage consumes that frozen artifact.
        "test_accesses": 0,
        "consumes_frozen_test_artifact": args.mode == "final",
        "recall_ceiling": recall_ceiling,
        "ranker_model": selected_ranker,
        "score_blend_alpha": selected_alpha,
        "mmr_lambda": selected_lambda,
        "table": rows, "latency_ms_per_user": latency,
    }
    save_json(out, DIR_RES / f"funnel_{args.split}.json")
    print("PROTOCOL_FUNNEL=" + json.dumps(out, ensure_ascii=False, sort_keys=True))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
