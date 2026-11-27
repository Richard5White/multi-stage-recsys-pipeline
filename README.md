# Multi-Stage Recommender System Pipeline

[![tests](https://github.com/Richard5White/multi-stage-recsys-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/Richard5White/multi-stage-recsys-pipeline/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end recommendation system built on MovieLens-1M: popularity and
ItemCF recall, a PyTorch Two-Tower retriever, FAISS ANN search, DeepFM/DIN/ESMM
ranking, validation-selected RRF fusion, calibrated recall/ranker blending and
MMR diversity analysis.

> 中文简介：这是一个可复现的多阶段推荐系统工程项目，覆盖数据划分、特征工程、
> 多路召回、深度精排、分数校准、FAISS 检索、离线评估与批量推理基准。项目特别
> 强调验证集选参与防止标签泄漏，而不是只展示模型代码。

## Highlights

- **Multi-channel recall:** RRF fusion reaches **0.3305 Recall@50**, a 3.86%
  relative improvement over the Two-Tower channel.
- **Deep ranking:** DIN reaches **0.8388 AUC / 0.8334 GAUC** on validation.
- **Calibrated fusion:** validation selects 90% frozen RRF prior + 10% DIN rank
  signal, reaching **0.1213 Recall@10 / 0.0591 NDCG@10**.
- **ANN benchmark:** HNSW retains **99.94% Recall-vs-Flat@50** at about **253k
  in-process queries/s** for batch 512.
- **Protocol guards:** train-only features, causal DIN histories, frozen final
  config, explicit candidate/user alignment and zero ground-truth injection.

![Recall channel comparison](assets/figures/recall_comparison.png)

![Ranking comparison](assets/figures/ranking_comparison.png)

![FAISS trade-off](assets/figures/faiss_tradeoff.png)

## System architecture

```mermaid
flowchart LR
    A[MovieLens-1M] --> B[Chronological split]
    B --> C[Train-only features]
    C --> D1[Popularity]
    C --> D2[ItemCF]
    C --> D3[Two-Tower]
    D3 --> E[FAISS]
    D1 --> F[RRF fusion]
    D2 --> F
    E --> F
    F --> G[Candidates]
    C --> H[DeepFM / DIN / ESMM]
    G --> I[Validated score calibration]
    H --> I
    I --> J[MMR analysis]
    J --> K[Top-K]
```

## Repository layout

```text
.
├── scripts/                 # data, training, evaluation and benchmark entrypoints
├── src/recsys/              # reusable data/model/recall/evaluation modules
├── tests/                   # metrics, leakage, model and protocol tests
├── docs/                    # architecture, protocol and full result tables
├── results/public/          # reviewed lightweight result summary
└── assets/figures/          # reproducible publication figures
```

## Quick start

```bash
conda create -n recsys python=3.10 -y
conda activate recsys
pip install -r requirements.txt

python scripts/download_ml1m.py
python scripts/audit_environment.py
```

Smoke run on physical GPU 2:

```bash
mkdir -p logs results checkpoints data/processed

CUDA_VISIBLE_DEVICES=2 python -u scripts/run_core_protocol.py \
  --seed 2024 --epochs_tt 1 --epochs_rank 1 --skip_tests
```

Formal sequential run (validation selection automatically followed by frozen
final evaluation):

```bash
CUDA_VISIBLE_DEVICES=2 python -u scripts/run_core_protocol.py \
  --seed 2024 --epochs_tt 8 --epochs_rank 10
```

Label-free latency benchmark:

```bash
CUDA_VISIBLE_DEVICES=2 python -u scripts/benchmark_inference.py \
  --seed 2024 --warmup 10 --repeats 40
```

Generate the public figures:

```bash
python scripts/generate_public_figures.py
```

## Results

See [the full result report](docs/RESULTS.md) and the machine-readable
[`metrics_summary.json`](results/public/metrics_summary.json).

The reported latency is an **in-process offline benchmark**, excluding HTTP,
serialization and network overhead. Ranking ran on an RTX 3090; the installed
FAISS package used CPU indexes.

## Evaluation integrity

The code never inserts a ground-truth test item into a candidate list. All model
and fusion choices are validation-selected and written into a frozen config.
See [the protocol documentation](docs/PROTOCOL.md) for the exact boundary and a
transparent note about test-artifact inspection during engineering iterations.

## Tests

```bash
pytest tests -q
```

## Attribution

This repository is derived from the MIT-licensed
[`SeupLio/ugc-recsys-pipeline`](https://github.com/SeupLio/ugc-recsys-pipeline).
See [NOTICE.md](NOTICE.md) for the modifications and attribution details.

## License

MIT. See [LICENSE](LICENSE).
