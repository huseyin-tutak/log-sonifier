# Contributing to `log-sonifier`

Contributions, bug reports, new acoustic profiles, and documentation improvements are welcome.

## Local Setup

```bash
git clone https://github.com/huseyin-tutak/log-sonifier.git
cd log-sonifier
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -e ".[dev]"
# macOS / Linux
.venv/bin/pip install -e ".[dev]"
```

## Quality Checks

Before opening a pull request, please ensure all checks pass:

```bash
pytest -v --cov=log_sonifier
ruff check src tests scripts
mypy src
```

## Guidelines

- Keep the core runtime dependency footprint minimal (`numpy`, `sounddevice`, `rich` + Python stdlib).
- Never block the `stdin -> stdout` pass-through loop with audio synthesis or network I/O.
- Guarantee all synthesized audio buffers remain finite `float32` within `[-1.0, 1.0]`.
- Add unit tests for every new feature or bug fix.
