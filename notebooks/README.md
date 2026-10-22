# notebooks/

Exploration and presentation figures only.

Rules:
- Notebooks import from `src/stockpred/`. They never define pipeline logic, and never run other notebooks.
- Outputs are stripped before committing (enforced by a pre-commit hook once the environment is set up).
- Use "Restart and run all" before sharing; hidden state makes results unreproducible.
- Name files `NN_short_description.ipynb` (e.g., `01_data_profiling.ipynb`).
