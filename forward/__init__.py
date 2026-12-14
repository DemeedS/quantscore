"""Forward test: the frozen config, its logs, and the replay that feeds them.

    .venv/bin/python run_forward.py          # hourly run (cron)
    .venv/bin/python run_forward.py summary  # live results vs baseline

The frozen config and the pre-registered success criteria live in
forward/frozen.py and MUST NOT change while the test runs.
"""

from .frozen import (ASSETS, BASELINE, CREATED, CRITERIA, FORWARD_START,
                     FROZEN_CONFIG)

__all__ = ["ASSETS", "BASELINE", "CREATED", "CRITERIA", "FORWARD_START",
           "FROZEN_CONFIG"]
