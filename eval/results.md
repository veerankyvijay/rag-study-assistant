Retrieval on 15 questions, sample PDF, chunks of 40 words (overlap 10).

| Embedder | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR | ms/query (CPU) |
|---|---|---|---|---|---|---|
| word hashing (baseline) | 28 | 0.47 | 0.87 | 0.93 | 0.658 | 0.1 |
| all-MiniLM-L6-v2 | 28 | 0.40 | 0.87 | 0.93 | 0.628 | 99.6 |
