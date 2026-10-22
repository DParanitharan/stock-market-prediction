# configs/

Run settings (universe rules, date splits, horizons, model hyperparameters) live here as YAML files. Code reads them; values are never hard-coded.

Rules:
- A config file is added **together with the code that reads it**. No config that nothing uses.
- One source of truth per setting.
- Every run records the exact settings it ran with, alongside its outputs.
- Each setting notes where its value came from: decided in advance, tuned on validation data, or taken from the literature.
