# Adaptive LightYolo-SSO: Gated WSN-YOLO for Energy-Efficient Fault Localisation in Wireless Sensor Networks

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.11-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Code, trained gates, exported graphs, and result files for the paper

> M. H. Masum and B. Raj, "Calibrated Early Exit for Fault Localisation on Sensor Network Gateways," 2026.

This repository extends **[LightYolo-SSO](https://github.com/mh-masum6875/LightYolo-SSO)**, the code of the companion study that built the WSN-FaultBench benchmark and the WSN-YOLO detector (0.33 M parameters, selected by an Enhanced Sperm Swarm Optimisation architecture search). The detector is used here unchanged and frozen.

![The gated detector](paper3/figures/fig_method.png)

## Idea

A fault detector for sensor networks runs its whole network on every measurement window, although most windows contain no fault. WSN-YOLO localises spike, stuck-at, drift, and noise faults in time and sensing modality. Here a small gate reads WSN-YOLO's backbone features at one exit layer, pooled separately over each sensor band of the window image, and gives a score for the presence of a fault.

* If the score is below a threshold, the window is reported **fault-free** and the remaining layers are skipped.
* Every other window runs the **unchanged detector** and keeps exactly its fault boxes.
* The threshold is set on validation data in Neyman-Pearson form, so that a chosen share b of the faulty validation windows (1% in the main results) falls below it.

A fault decision cannot stop the detector early, because the boxes are still needed; only a confident fault-free decision does.

## Main results (WSN-FaultBench loc_hard, test split, mean of 3 detector seeds x 3 gate seeds)

| | Value |
|---|---|
| Exit and pooling (chosen on validation) | layer 21 (27.3% of FLOPs), band average and max |
| Gate | 32,897 parameters, 0.04% of the detector's FLOPs, test AUROC 0.978 |
| Released windows at b = 1% | 49.3% of fault-free, 0.92% of faulty |
| mAP@0.5 / mAP@0.5:0.95 | 0.878 / 0.779 gated against 0.877 / 0.779 full |
| Compute saved | 20.0% at 45% faulty windows, 32.3% at 10%, 35.4% at 1% |
| Raspberry Pi 4 (ONNX Runtime, CPU) | about 15% lower latency and net energy per window at 45% faulty windows, about 25% at 10% |
| Baselines | uncalibrated 0.90 confidence releases 3.6% of faulty windows; best raw-signal statistic releases only 12.3% of fault-free windows; an external MobileNetV3-Small cascade costs 9.6% more compute than the detector alone |
| Pooling control | at layer 21 and about 33 k parameters, band avg+max pooling reaches AUROC 0.978 and saves 19.9%; global avg+max 0.959 and 15.3% |
| True detections lost | about 1.1 full-detector true positives per run (of 1,121) fall in released windows |
| Scope | on IBRL windows outside the benchmark's stability screen the gate releases only 12.3% and forwards the rest to the full detector |
| Separate calibration | gates fitted on 10,000 training windows and selected on the other 1,745 choose the same exit and pooling; threshold on the untouched validation split: 47.3% of fault-free and 0.77% of faulty windows released |
| Raw-signal gates | 1D-CNN on the 4 x 64 window: AUROC 0.961, saves 10.9%; gradient boosting on 11 statistics per band: AUROC 0.983, saves 15.7% under the same rule (its C version takes 38.5 us per window on one Xeon core) |
| Two-stage exit | gradient-boosting pre-gate, then the band gate, one shared 1% budget: saves 21.3%, 34.4%, and 37.8% at 45%, 10%, and 1% faulty windows |
| Unseen fault type | with one fault type held out of fitting and calibration, every gate tested released windows of that type above the target (band gate: 9.1% for spikes) |
| Held-out calibration (threshold on one test half, evaluation on the other, 200 cuts) | every gate releases 1.19% to 1.23% of faulty windows at b = 1% (expected 1.20%); compute saved at 45% faulty windows: backbone gate 21.7%, raw-signal gradient boosting 33.9%, two-stage 34.6% |
| Shifted pooling regions | rolling the band regions by half a band leaves AUROC (0.977 against 0.978) and release unchanged; the gain over global pooling comes from row regions, not band alignment |

The full set of results, with every policy, bound, corruption, and the second sensor source (LWSNDR), is in `paper3/results/`.

## Repository layout

```
paper3/
  code/        p3_extract.py   one frozen pass per detector: pooled features at layers 14/21/28/37 + detections
               p3_gate.py      gate training, release rule, policies, cost model, corruptions, per-node analysis
               p3_cascade.py   external MobileNetV3-Small cascade baseline
               p3_export_onnx.py  splits WSN-YOLO into two ONNX graphs (layers 0..L + gate, layers L+1..end)
               p3_common.py    shared loaders, mAP and AUROC, Neyman-Pearson threshold
               p3_revision.py  95%-confidence threshold, split calibration, pooling controls, paired true positives
  slurm/       SLURM jobs used on the DICC cluster (main analysis, 320/256 px training, low-resolution gate)
  pi/          Raspberry Pi 4 latency and energy measurement (p3_pi_measure.py, run scripts, PI_STEPS.md)
               p3_round2.py    mAP of the raw-signal gates, separate calibration, held-out fault types
               p3_twostage.py  two-stage exit (raw-signal pre-gate, then the band gate)
               p3_round3.py    per-window gate scores for held-out calibration, and the shifted-region control (DICC)
               p3_round3_local.py  held-out calibration, two-stage with the shared budget k - 1, loss by fault type
  raw_gates/   raw-signal gates (1D-CNN, multilayer perceptron, gradient boosting) and the C gradient-boosting gate
  analysis/    p3_supplement.py (raw-signal baselines, exported-gate check), p3_unscreened.py (windows outside the stability screen)
  results/     JSON result files from which every number in the paper is computed
  gates/       trained gates (loc_hard, loc_lwsndr) with their thresholds
  onnx/        exported graphs used on the Raspberry Pi and gate_config.json
  figures/     figures of the paper; fig_method.drawio opens in draw.io / diagrams.net
  RUN_DICC.md  how the jobs were run, step by step
legacy/        the first early-exit prototype (binary classifier on a width-0.6 backbone); not used in the paper
```

The YOLOv7 code at the top level (`models/`, `utils/`, `train.py`, `test.py`, ...) is the base on which LightYolo-SSO is built.

## Reproducing

1. Clone LightYolo-SSO and generate WSN-FaultBench (`loc_hard`, `loc_lwsndr`) with its benchmark generator; train or download the three WSN-YOLO seeds.
2. Put `paper3/code` next to it and set `PYTHONPATH` to include the LightYolo-SSO code.
3. Run the jobs in `paper3/slurm` (or the commands inside them) as described in `paper3/RUN_DICC.md`:
   `p3_main` (gate analysis, a few GPU hours, no detector training), `p3_res` (WSN-YOLO at 320 and 256 px), `p3_lowres`.
4. Export the two graphs with `p3_export_onnx.py` and measure them on the Pi with `paper3/pi/` (`PI_STEPS.md`).
5. Run the raw-signal gates in `paper3/raw_gates` (CPU, see its README), then `p3_round2.py` and `p3_twostage.py` (step 5 of `RUN_DICC.md`).
6. Held-out calibration: `p3_round3.py` on DICC (step 6 of `RUN_DICC.md`), `raw_gates/raw_scores.py`, then `p3_round3_local.py`.
7. Raspberry Pi, whole path from raw readings to fault boxes: `paper3/pi/round3` (`PI_STEPS.md`).

Hyperparameters of the gate: two-layer perceptron with 64 hidden units, Adam (learning rate 1e-3, weight decay 1e-4), batch 256, dropout 0.2, 40 epochs, best validation AUROC epoch kept. For sources with fewer than 1/b faulty validation windows (loc_lwsndr), the threshold is set out of fold (`p3_gate.py --calib oof`).

## Citation

If you use this code, please cite the paper above and the companion WSN-YOLO study:

> M. H. Masum, B. Raj, and S. S. Showmik, "WSN-YOLO: Enhanced sperm swarm optimisation for ultra-lightweight fault detection and localisation in wireless sensor networks," submitted to *IEEE Sensors Journal*, 2026.

## Acknowledgment

Supported by the Universiti Malaya Research Excellence Grant (UMREG) under Grant UMREG010-2024. Built on [YOLOv7](https://github.com/WongKinYiu/yolov7).

## License

MIT, see `LICENSE`.
