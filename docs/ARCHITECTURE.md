# Architecture

```mermaid
flowchart LR
    A[MovieLens-1M] --> B[Chronological split]
    B --> C[Train-only features]
    C --> D1[Popularity]
    C --> D2[ItemCF]
    C --> D3[Two-Tower]
    D3 --> E[FAISS Flat / IVF / HNSW]
    D1 --> F[RRF fusion]
    D2 --> F
    E --> F
    F --> G[Candidate set]
    C --> H1[DeepFM]
    C --> H2[DIN]
    C --> H3[ESMM]
    G --> I[Recall-prior / rank-score calibration]
    H1 --> I
    H2 --> I
    H3 --> I
    I --> J[MMR validation]
    J --> K[Top-K recommendations]
```

The final configuration is selected entirely on validation data, serialized,
hashed and then applied without parameter search in final mode.
