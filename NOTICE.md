# Attribution and modifications

This project started from the MIT-licensed
[`SeupLio/ugc-recsys-pipeline`](https://github.com/SeupLio/ugc-recsys-pipeline).
The original MIT license is retained in `LICENSE`.

The public version in this repository substantially restructures the experiment
protocol and focuses on a compact multi-stage recommendation pipeline. Major
changes include:

- validation-only selection for recall fusion, ranker, score calibration and MMR;
- removal of ground-truth insertion into ranking candidates;
- frozen test artifacts with access receipts and dataset fingerprints;
- causal DIN history masking and protocol guard tests;
- calibrated fusion of RRF recall order and DIN ranking scores;
- reproducible, label-free FAISS and batch-inference benchmarks;
- curated public reports and figures without datasets or model checkpoints.
