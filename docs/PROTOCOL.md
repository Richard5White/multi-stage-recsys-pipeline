# Evaluation protocol

## Split and feature boundary

Interactions are ordered per user. Training, validation and test targets are
disjoint. User/item statistics, behavior sequences, popularity distributions and
negative sampling probabilities are built from training interactions only. DIN
uses a per-example causal history mask so the current target cannot appear in its
own behavior sequence.

## Selection boundary

The following choices are made on validation data only:

1. RRF channel weights;
2. ranker checkpoint and ranker family;
3. calibrated recall/ranker blend coefficient;
4. MMR diversity coefficient.

The resulting configuration is serialized and hashed before final evaluation.
Final mode refuses to search parameters. Candidate artifacts include explicit
user IDs to prevent row-order mismatches.

## Leakage guards

- train/validation/test interaction-overlap tests;
- validation/test user-partition checks;
- causal DIN history tests;
- frozen-config checks in final mode;
- ground-truth candidate injection count fixed at zero;
- test-label access receipts.

## Interpretation limitation

The raw test file was opened once and sealed into a frozen artifact. During
engineering development, that artifact was evaluated for rank-4, rank-10 and the
calibrated blend. Method and alpha selection were performed on validation, but
the test artifact was inspected across iterations. These numbers are therefore
presented as a transparent engineering benchmark, not a paper-style single-shot
blind estimate.
