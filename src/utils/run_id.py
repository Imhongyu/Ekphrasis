"""UTC run identifiers for isolating pipeline outputs under data/runs/<run_id>/."""

from datetime import datetime, timezone


def new_run_id() -> str:
    """Compact UTC stamp suitable as a directory name: YYYYMMDD_HHMMSS."""
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
