# scripts/

Thin command-line entry points (download, build dataset, train, evaluate). Each script parses arguments, loads a config, and calls functions in `src/stockpred/`. **No logic lives here**, so everything stays testable in the library.
