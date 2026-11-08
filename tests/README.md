# tests/

Run with `pytest`. Tests use small synthetic fixtures, never real downloads or the network.

`unit/` tests one function at a time, `property/` tests invariants (such as no look-ahead), `data/` checks table contracts, `integration/` runs the pipeline end to end on a tiny dataset, and `fixtures/` holds the small input files.

Every validation check has a test showing it can fail.
