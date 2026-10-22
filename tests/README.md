# tests/

Run with `pytest`. Tests use small synthetic fixtures only: never real downloads, never the network, never production data.

| Folder | What it tests |
|---|---|
| `unit/` | One function at a time, including edge cases (empty input, missing values, holidays, zero volume) |
| `property/` | Invariants over many generated inputs, e.g., **features at date t never change when future data changes** (no look-ahead) |
| `data/` | Data contracts: schema, types, ranges, uniqueness, freshness of each table |
| `integration/` | The pipeline end to end on a tiny fixture dataset (smoke tests) |
| `fixtures/` | Tiny hand-made input files used by the tests above |

Rules:
- Write each test together with the function it tests.
- Every validation check has a test proving it **can fail**.
- Also planned: a smoke test (the model can overfit a tiny dataset), a determinism test (same seed gives the same model), and a fixed-seed metric regression test.
- No full training in tests; that belongs to the pipeline.
