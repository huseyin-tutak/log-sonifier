"""Allow invoking the CLI via ``python -m log_sonifier``."""

from log_sonifier.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
