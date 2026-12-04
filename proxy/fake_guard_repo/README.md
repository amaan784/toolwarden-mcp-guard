Stand-in for Member B's `data/` and `guard/` packages, used ONLY by `../test_guard_v1.py`.
`GuardScorer` here is a keyword rule, not a model: it exists to check that the adapter builds the right
rows, uses the right thresholds and fails closed. It says nothing about the real checkpoints.
