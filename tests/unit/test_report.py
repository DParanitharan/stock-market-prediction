from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from stockpred.eda import returns
from stockpred.utils import report


def test_figures_are_written(tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [1.0, 2], "b": [2.0, 1]})
    figures = [
        report.lines(frame, "t", "x", "y", reference=1),
        report.grouped_bars(frame, "t", "x", "y"),
        report.histogram(frame["a"], "t", "x", log_x=True),
        report.heatmaps({"c": frame.corr()}, "t"),
        report.qq(returns.qq_points(pd.Series(np.arange(50.0)), n=10), "t"),
        report.over_time(frame, "t", "y"),
    ]
    assert all(isinstance(f, Figure) for f in figures)
    assert report.save_figure(figures[0], "x", tmp_path).exists()
    assert report.save_table(frame, "x", tmp_path).exists()
