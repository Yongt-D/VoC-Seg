"""Module entry point for `python -m rs_risk_agent`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
