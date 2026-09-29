"""Dataset loading for local eval files."""

from pathlib import Path

import pandas as pd

DEFAULT_GPQA_PATH = Path.home() / "llm_dataset" / "gpqa_diamond" / "gpqa_diamond.csv"

GPQA_COLUMNS = (
    "Record ID",
    "High-level domain",
    "Question",
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)


def load_gpqa(path: Path | None = None) -> pd.DataFrame:
    """Load GPQA Diamond and keep the original row index for shuffling."""
    csv_path = Path(path) if path is not None else DEFAULT_GPQA_PATH
    if not csv_path.is_file():
        raise FileNotFoundError(f"GPQA file not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    missing = [name for name in GPQA_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {', '.join(missing)}")
    return frame


def take_rows(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    """Return every row, or a seeded sample of `limit` rows."""
    if limit is None:
        return frame
    if limit < 1:
        raise ValueError("limit must be at least 1, or omitted to score every row")
    if limit > len(frame):
        raise ValueError(f"limit {limit} is larger than the dataset ({len(frame)} rows)")
    return frame.sample(n=limit, random_state=seed)
