# Contributing

Use Python 3.12 and install `requirements-dev.txt`. Run `ruff check .` and `pytest -q` before opening a change. Include a regression test for behavioral fixes and preserve the offline/live distinction. Do not commit user uploads, credentials, model weights or unreviewed generated memories.

Performance claims require the code commit, dependency snapshot, GPU/driver, model revision, input manifest, cache state, concurrency, warmup and raw successful/failed request records. A scripted controller tests plumbing; it is not a model benchmark. Contributions that add tools must define input validation, resource limits and trust boundaries.

Project code is Apache-2.0; upstream models and datasets retain their own licenses. No claim of production security review or benchmark leadership is made.
