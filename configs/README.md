# configs/

Run settings as YAML. `data.yaml` names the raw snapshot each source is built from (read by `scripts/build_interim.py`). `splits.yaml` holds the label horizon and the split years (read by `stockpred.data.splits.make_folds`). `features.yaml` holds the universe, feature and baseline rules, the dropped signal dates, the model features and the leakage bounds (read by `stockpred.features.panel.settings`).
