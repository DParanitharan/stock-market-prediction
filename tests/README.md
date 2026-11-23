# tests/

Run with `pytest`. Tests use small synthetic fixtures, never real downloads or the network.

`unit/` tests one function at a time, including the checks that features never use the future, and `data/` checks table contracts.

Every validation check has a test showing it can fail.
