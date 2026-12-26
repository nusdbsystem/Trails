Lookups in the benchmark data (`exp_data/benchmark/`): the scores and the training results of every model.

| File | What it does |
|---|---|
| `store.py` | reads and writes the data files (their layout is in `docs/benchmark_data.md`) |
| `tabular.py` | the MLP search space on Frappe, Diabetes and Criteo |
| `image.py` | NAS-Bench-101 and NAS-Bench-201 |
| `interface.py` | one interface over the search spaces, which the simulated model selection asks |
