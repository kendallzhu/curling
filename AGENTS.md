  # Project instructions

  Before working on this repository, read `CLAUDE.md` and follow its project guidance.

  Run the core training-pipeline tests with:

  ```bash
  scripts/test_core.sh
  ```

  The core script includes evaluation and demo-facing tests, including slow cases in those areas.
  The complete suite, including exploratory throw-geometry tests, is available with
  `scripts/test_all.sh`. See `tests/README.md` for the suite boundaries.

  Use the project virtualenv for all Python commands: `venv/bin/python`.

## Scratch notebook imports

  Scratch notebooks may be launched with either the repository root or `scratch/` as the
  working directory. Before importing repository modules, find the repository root by walking
  upward until the project module is present, then prepend that directory to `sys.path`:

  ```python
  import sys
  from pathlib import Path

  repo_root = Path.cwd().resolve()
  while not (repo_root / "data_generation.py").exists():
      repo_root = repo_root.parent
  sys.path.insert(0, str(repo_root))
  ```

  Do this before imports such as `import data_generation` or `from scratch import ...`.

## API verification and smoke tests

  Before calling project APIs from new orchestration code, inspect or verify their exact
  signatures, especially keyword-only arguments. After adding a workflow, run a minimal
  end-to-end smoke test with tiny sizes before relying only on unit tests; this catches wiring,
  argument-shape, and integration errors that isolated tests may miss.

  Keep changes focused and preserve unrelated user work.

## Worklog ordering

Keep cumulative worklogs in reverse chronological order, with the newest entry at the top. When
entries share a date, place the most recently added entry before older entries from that date.

## Worklogs

Keep performance-only benchmarks, profiling, and changes that only reduce runtime in the
cumulative worklog at `reports/worklogs/performance.html`. Do not duplicate these entries in the
self-play training worklog. Put shared plot assets under `reports/worklogs/assets/` and link them
from the relevant worklog.

Use `reports/worklogs/self_play_training.html` for experiments about training or modeling behavior
and changes that affect training data, targets, or model results. Performance-only profiles belong
only in the performance worklog, even when they run self-play code or record training metrics for
parity checks. Add dated self-play entries at the top rather than creating a separate worklog file
for that date. Each entry must begin with a concise, exactly two-sentence summary and include an
informative plot of the results or behavior change. Label plot axes and units, identify the run or
data source, mark estimates clearly when exact data is not available, and keep the HTML readable in
Chromium.
