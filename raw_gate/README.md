# Raw-signal gates

These gates read the 4 x 64 sensor window instead of the detector's features. They run on a CPU in minutes.

Make a folder `raw_data/` with

- `raw.part.npz` from `python extract.py <loc_hard benchmark folder> raw_data/raw` (rerun until it prints 14682 of 14682)
- `manifest.csv`, `train.txt`, `val.txt`, and `test.txt` from `rebuild-v2/data/benchmarks/loc_hard/` of [LightYolo-SSO](https://github.com/mh-masum6875/LightYolo-SSO)

Run everything from this folder. Scripts without an argument read the data folder from `RAW_DIR` (default `raw_data`).

| Script | Output |
|---|---|
| `python run1d.py raw_data res1d.json` | 1D-CNN (three seeds) and multilayer-perceptron gates |
| `python rungb.py raw_data resgb.json` | gradient-boosting gate on 11 statistics per band |
| `python compare_gates.py` | matched-release comparison with the exported backbone gate |
| `python decisions.py` | `rawgate_released_test_ids.json`, the windows each gate releases (input of `../src/gate_protocols.py`) |
| `python lofo_raw.py` | `lofo_raw.json` and `window_fault_types.json`, one fault type held out |
| `python raw_scores.py raw_data ../results/raw_scores.npz` | validation and test scores per window (input of `../src/heldout_calibration.py`) |
| `python export_gb_c.py raw_data` | `gb_model.h`, `test_windows.u8`, `test_probs.f64` |
| `gcc -O2 -o gb_gate gb_gate.c -lm && ./gb_gate` | C gate: checks itself against scikit-learn and times one window; `-shared -fPIC -DGB_LIB` builds the library used on the Pi |

`lib1d.py` holds the shared loader, networks, and threshold rule: the (k + 1)-th lowest score of the faulty validation windows, k = floor(0.01 n_f).

The results use scikit-learn 1.9.1 and PyTorch on CPU. Another scikit-learn version gives the same ranking (test AUROC 0.983) but can move the 1% threshold.
