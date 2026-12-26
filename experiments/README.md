# The experiments of the paper

`reproduce.md` in the repository folder says what each command does and which numbers changed.

| Here | Content |
|---|---|
| `reproduce.py` | the one entry: `python experiments/reproduce.py <command>`, a command being a table or a figure |
| `table2.py` | Table 2, and the weights of JacFlow (Eq. 3) |
| `fig7.py` ... `fig14.py` | one file per figure: its experiment and its drawing. `fig8.py` also has the speed-ups of Section 6.3 |
| `fig8_check.py`, `fig8_expected.json` | compare Figure 8 and the speed-ups with the numbers of the paper |
| `fig11.sh` | measures Figure 11 in the container; `fig10.py`, run directly, measures the waiting times of Figure 10(b) |
| `plot.py` | what the figures share: the settings of matplotlib, markers, the legend as a file |
| `common.py` | the two folders `measured/` and `out/`, and three small helpers |
| `benchmark/` | the scripts that built the benchmark data: `export_nasbench101.py`, `export_nasbench201.py` (the public benchmarks), `train_models.py` and `score_models.py` with their `.sh` (the tabular benchmark), `filter_runs.py` (the stored runs of the filtering phase), `knas.py` (the KNAS baseline) |
| `measured/` | the three files of measured times that the commands read and cannot make: `fig10b_data_waiting_time.json`, `fig11_filtering_latency.json` (also used by Fig. 10a), `fig12a_criteo_scoring_seconds.json` |
| `out/` | what the commands write, named after the figure: result files (`fig8_criteo.json`) and panels (`fig8_criteo.pdf`). Not kept in the repository |
| `tests/` | `test_fig8.py` guards Figure 8 and the speed-ups against later changes |
| `requirements.txt` | the Python packages for running `reproduce.py` without Docker |

Every file finds the engine by itself (`model_selection/` is put on the Python path in its first lines), so
the commands of `reproduce.md` work from the repository folder without any setup.
