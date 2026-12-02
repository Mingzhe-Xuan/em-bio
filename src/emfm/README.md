# emfm

The package separates data identity and splitting (`data/`), prediction models
(`models/`), distribution metrics (`evaluation/`), and external condition
contracts (`adapters/`). Scientific conclusions require independent experimental
evidence; unit-test success alone does not establish superiority to another model.

Each module has its own README. The experimental protocol and baseline audit
live in `docs/research/`; model integration is incomplete until its actual
fit/predict contract and held-out evaluation have run successfully.
