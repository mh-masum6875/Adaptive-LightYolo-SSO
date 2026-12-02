# Raw-signal gates (Paper 3, policies (viii) and (ix), Sections V-C and VI)

These gates read the 4 x 64 sensor window itself instead of the detector's features. They run on a CPU in minutes.

## Data

Make a folder `raw_data/` with:

- `raw.part.npz` from `python extract.py <loc_hard benchmark folder> raw_data/raw` (reads the benchmark images; rerun until it prints 14682 of 14682)
- `manifest.csv`, `train.txt`, `val.txt`, `test.txt` copied from `rebuild-v2/data/benchmarks/loc_hard/` of [LightYolo-SSO](https://github.com/mh-masum6875/LightYolo-SSO)

Run everything from this folder. Scripts that take no argument read the folder from `P3_RAW_DIR` (default `raw_data`).

| Script | Output | Paper |
|---|---|---|
| `python run1d.py raw_data res1d.json` | 1D-CNN (three seeds) and multilayer-perceptron gates | Table IV, Section V-C |
| `python rungb.py raw_data resgb.json` | gradient-boosting gate on 11 statistics per band | Table IV, Section V-C |
| `python cmp.py` | matched-release comparison with the exported band gate | Section V-C |
| `python decisions.py` | `rawgate_released_test_ids.json`, the windows each raw gate releases (input of `../code/p3_round2.py`) | Table IV mAP |
| `python lofo_raw.py` | `lofo_raw.json` and `window_fault_types.json`, one fault type held out | Section V-C |
| `python raw_scores.py raw_data ../results/raw_scores.npz` | per-window validation and test scores of the 1D-CNN and gradient-boosting gates (input of `../code/p3_round3_local.py`) | Table III |
| `python export_gb_c.py raw_data` | `gb_model.h`, `test_windows.u8`, `test_probs.f64` | Section VI |
| `gcc -O2 -o gb_gate gb_gate.c -lm && ./gb_gate` | C gate: checks itself against scikit-learn and times one window; `-shared -fPIC -DGB_LIB` builds the library used on the Pi | Sections III-C, V-J |

`lib1d.py` holds the shared loader, networks, and threshold rule. The threshold is the same empirical rule as the band
gate: the (k + 1)-th lowest score of the faulty validation windows, k = floor(0.01 n_f).

Results were produced with scikit-learn 1.9.1 and PyTorch on CPU. A different scikit-learn version gives the same
ranking (test AUROC 0.983) but can move the 1% threshold, which rests on six faulty validation windows (Section V-C).
