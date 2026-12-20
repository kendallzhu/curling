# Curling Simulator

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv venv
venv/bin/python -m pip install -r requirements.txt
```

In VS Code, select `venv/bin/python` as the Python interpreter and notebook kernel.

## Run

```bash
venv/bin/python demo.py
venv/bin/python -m pytest -q
```

The demo maximizes after its first frame; use `--small` for a smaller window.
Board changes appear immediately while throw suggestions and previews update
in the background. Once a search finishes, Bot NN is selected automatically;
Greedy is selected when Bot NN is unavailable. This does not release a stone.

## Head-to-head replays

Record 50 games against safe greedy with the model without hammer. This uses
the head-to-head evaluation settings and sorts games by model score, worst first:

```bash
venv/bin/python self_play_evaluation.py --checkpoint weights/self_play/2026-12-20_selfplay_2k_adaptive_replay_v1/checkpoints/m_50.npz --output stats/head_to_head_replays.npz
venv/bin/python demo.py --replay stats/head_to_head_replays.npz
```

In the replay, click Throw to step through the recorded releases. Use
`--replay-game 1` for the next game, and so on. The recorder defaults to seed
2026 and a 10-by-10 search grid; `--model-team 1` records games with hammer.
It also saves a `_throw_details.csv` beside the archive. For each model throw,
this shows the aim, release, offset, their scores, and the best exact and weighted scores
from the evaluation's candidate grid. Scores are from the model team's
perspective. CSV angles use the release convention, which has the opposite
sign from the demo's displayed angles; the replay's console output uses the
display convention.
