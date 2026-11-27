# Experiment results

All tables are generated from `results/public/metrics_summary.json`. Dataset:
MovieLens-1M. Ranking metrics use 3,504 final-test users.

## Recall stage

| Channel | Recall@10 | Recall@20 | Recall@50 | NDCG@20 |
|---|---:|---:|---:|---:|
| Popularity | 0.0434 | 0.0659 | 0.1227 | 0.0273 |
| ItemCF | 0.0716 | 0.1241 | 0.2451 | 0.0486 |
| Two-Tower | 0.1139 | 0.1841 | 0.3182 | 0.0732 |
| RRF fusion | **0.1190** | **0.1921** | **0.3305** | **0.0768** |

Fusion improves Recall@50 by 3.86% relative to the Two-Tower channel.

## Rank stage

| Model | Validation AUC | Validation GAUC | Final Recall@10 | Final NDCG@10 |
|---|---:|---:|---:|---:|
| DeepFM | 0.8226 | 0.8169 | 0.0893 | 0.0426 |
| DIN | **0.8388** | **0.8334** | 0.0902 | 0.0431 |
| ESMM | 0.8162 | 0.8111 | 0.0902 | 0.0444 |
| DIN + calibrated recall prior | — | — | **0.1213** | **0.0591** |

Validation selected DIN and a blend coefficient of 0.1: 10% DIN rank
percentile plus 90% frozen RRF prior. This avoids destroying the strong recall
ordering while retaining useful ranker signal.

## Performance benchmark

The latency benchmark is in-process and excludes HTTP, serialization and network
time. Ranking runs on an RTX 3090; FAISS indexes are CPU indexes.

| Component | Batch | P95 | Throughput | Recall vs Flat@50 |
|---|---:|---:|---:|---:|
| DIN rank inference | 512 | 2.29 ms | 225k candidates/s | — |
| FAISS Flat | 512 | 8.42 ms | 61k queries/s | 100.00% |
| FAISS IVF100, nprobe=10 | 512 | 1.66 ms | 329k queries/s | 96.12% |
| FAISS HNSW32, efSearch=64 | 512 | 2.03 ms | 253k queries/s | 99.94% |
