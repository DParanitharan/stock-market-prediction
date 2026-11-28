"""Part 7: calm vs volatile market cut-offs, fixed from training data only."""

import pandas as pd


def cutoffs(
    vix: pd.Series, blocks: dict[str, tuple[pd.DatetimeIndex, pd.DatetimeIndex | None]]
) -> pd.DataFrame:
    """Each block's median VIX over its training signal dates and its training range, plus the
    scored dates' range and share above the cut-off for development blocks."""
    rows = {}
    for name, (train, scored) in blocks.items():
        level = vix.reindex(train)
        row = {
            "train_start": train[0],
            "train_end": train[-1],
            "cutoff": level.median(),
            "train_min": level.min(),
            "train_max": level.max(),
        }
        if scored is not None:
            later = vix.reindex(scored)
            row |= {
                "scored_min": later.min(),
                "scored_max": later.max(),
                "scored_share_volatile": (later > row["cutoff"]).mean(),
            }
        rows[name] = row
    return pd.DataFrame(rows).T
