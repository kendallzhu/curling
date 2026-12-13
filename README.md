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

New throws in the demo and bot search use clockwise or counterclockwise spin.
Their release position is the center line plus `9 m * tan(angle)`, with the
angle converted from degrees to radians. Search grids specify angle and speed
counts only.
