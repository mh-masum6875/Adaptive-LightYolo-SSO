# Result files

| File | Content | Script |
|---|---|---|
| `loc_hard.json`, `loc_hard.txt` | backbone gates, exits, policies, corruptions, and nodes on `loc_hard` | `src/backbone_gate.py` |
| `loc_hard_r320.json`, `loc_hard_r256.json` | the same at 320 and 256 px input | `src/backbone_gate.py` |
| `loc_lwsndr.json`, `loc_lwsndr_val.json` | second sensor source, threshold set out of fold and on the validation split | `src/backbone_gate.py` |
| `gate_controls_*.json`, `gate_controls_loc_hard_export_scores.npz` | pooling and capacity controls, high-confidence threshold | `src/gate_controls.py` |
| `gate_protocols_loc_hard.json` | mAP with the raw-signal gates, separate selection and calibration, unseen fault types | `src/gate_protocols.py` |
| `two_stage_loc_hard.json` | two-stage exit | `src/two_stage.py` |
| `heldout_scores.pkl.gz`, `raw_scores.npz` | per-window scores of the backbone and raw-signal gates | `src/heldout_scores.py`, `raw_gate/raw_scores.py` |
| `heldout_calibration.json` | window rule on the 200 held-out cuts | `src/heldout_calibration.py` |
| `detection_rule.json` | detection rule on the same cuts | `src/detection_rule.py` |
| `release_rules.json` | both rules and the fixed-level variant, with percentiles over the cuts | |
| `rule_exceedance.json` | share of cuts above the detection target | |
| `learn_then_test_rcps.json` | Learn-then-Test, RCPS, and the uncalibrated exit | |
| `heldout_nodes_later_period.json` | held-out nodes (five folds) and later period, with random controls, for both gates and both rules | |
| `shifted_detector.json`, `shifted_detector_*.pkl.gz` | detector retrained without the held-out nodes or the later period, for both gates and both rules | `src/shifted_detector.py` |
| `loss_by_fault_type.json` | release and misses by fault type and intensity | |
| `detection_delay.json` | delay from fault onset to report | `src/detection_delay.py` |
| `full_stream_saving.json` | expected saving on screened and unscreened windows combined | |
| `unscreened_windows.json` | release on windows outside the stability screen | `src/unscreened_windows.py` |
| `raw_baselines.json`, `export_agreement.json` | single-statistic baselines; exported gate against PyTorch | `src/raw_baselines.py` |
| `raw_gate_summary.json`, `raw_cnn_mlp_runs.json`, `raw_gradient_boosting_runs.json` | raw-signal gates | `raw_gate/` |
| `raw_gate_unseen_types.json`, `raw_gate_corruptions.json` | raw-signal gates on unseen fault types and corrupted windows | `raw_gate/lofo_raw.py`, `raw_gate/rawgate_corrupt.py` |

Files without a script are provided as results only.
