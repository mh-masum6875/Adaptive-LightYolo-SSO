# Calibrated Early Exit for Fault Localisation on Sensor Network Gateways

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.11+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A fault localiser on a sensor network gateway runs its whole network on every measurement window, although most windows hold no fault. This repository adds calibrated early exits to the WSN-YOLO localiser: a small gate releases the windows it judges fault-free, and every other window receives the unchanged detector's fault boxes.

![The raw-signal and backbone exits](figures/method.png)

## How it works

* **Raw-signal gate.** Gradient boosting on 11 statistics per sensor band of the 4 x 64 readings. A released window skips the whole detector.
* **Backbone gate.** A two-layer perceptron on WSN-YOLO's layer-21 features, pooled separately over each sensor band. A released window skips the remaining layers.
* **Window rule.** The threshold targets the share of faulty windows released (empirical Neyman-Pearson rule).
* **Detection rule.** The threshold targets the share of the detector's true detections lost (conformal risk control). A variant with a level fixed before calibration is included.

The detector is frozen: its output on every window that is not released is unchanged.

## Results

WSN-FaultBench `loc_hard`, thresholds set on one half of the test split and evaluated on the other, mean of 200 cuts, 1% target:

| Exit | Rule | Fault-free released | Faulty released | True detections lost | Compute saved (45% faulty) | Compute saved (10% faulty) |
|---|---|---|---|---|---|---|
| Backbone gate, layer 21 | window | 53.5% | 1.20% | 0.17% | 21.7% | 35.0% |
| Raw-signal gate | window | 60.6% | 1.20% | 0.20% | 33.9% | 54.6% |
| Backbone gate, layer 21 | detection | 74.0% | 2.69% | 0.48% | 30.4% | 48.6% |
| Raw-signal gate | detection | 82.8% | 3.09% | 0.48% | 46.9% | 74.8% |

On a Raspberry Pi 4, from raw readings to fault boxes, the raw-signal gate cut latency per window by 38% (window rule) and 51% (detection rule) at 45% faulty windows, with thresholds from one calibration half.

![Compute saving against the share of faulty windows](figures/compute_saving.png)

## Repository layout

| Folder | Content |
|---|---|
| `train.py`, `test.py`, `detect.py` | train, evaluate, and run the WSN-YOLO detector |
| `models/`, `utils/`, `cfg/`, `data/` | detector code, the WSN-YOLO architecture, and its training hyperparameters |
| `src/` | feature extraction, gates, release rules, evaluation, ONNX export |
| `raw_gate/` | raw-signal gates (gradient boosting, 1D-CNN, multilayer perceptron) and the C version of the gradient-boosting gate |
| `gates/` | trained backbone gates with their thresholds |
| `onnx/` | exported graphs: the full detector, layers 0 to 21 with the gate, and the remaining layers |
| `raspberry_pi/` | latency and energy measurement on the Raspberry Pi 4, with the measured results |
| `slurm/` | cluster jobs that run the experiments |
| `splits/` | held-out-node and later-period splits |
| `results/` | result files, listed in [`results/README.md`](results/README.md) |
| `figures/` | figures; `method.drawio` opens in draw.io |

Scripts in `src/`:

| Script | Purpose |
|---|---|
| `gate_common.py` | shared loaders, mAP, AUROC, and the threshold rule |
| `extract_features.py` | one pass of the frozen detector: pooled features at layers 14, 21, 28, and 37, and its detections |
| `backbone_gate.py` | trains the backbone gates and evaluates exits, policies, corruptions, and nodes |
| `gate_controls.py` | pooling and capacity controls, high-confidence threshold, lost true detections |
| `gate_protocols.py` | mAP with the raw-signal gates, separate selection and calibration, unseen fault types |
| `two_stage.py` | raw-signal gate followed by the backbone gate |
| `external_cascade.py` | MobileNetV3-Small cascade baseline |
| `heldout_scores.py`, `heldout_calibration.py` | window rule on the 200 held-out cuts |
| `detection_rule.py` | detection rule on the same cuts |
| `shifted_detector.py` | detector retrained without the held-out nodes or the later period |
| `detection_delay.py` | delay from fault onset to report |
| `raw_baselines.py`, `unscreened_windows.py` | single-statistic baselines; windows outside the stability screen |
| `export_onnx.py` | splits the detector into the graphs in `onnx/` |

## Getting started

The detector, its weights, and the WSN-FaultBench benchmark come from [LightYolo-SSO](https://github.com/mh-masum6875/LightYolo-SSO). Clone this repository inside it:

```bash
git clone https://github.com/mh-masum6875/LightYolo-SSO
cd LightYolo-SSO
git clone https://github.com/mh-masum6875/Adaptive-LightYolo-SSO
pip install -r Adaptive-LightYolo-SSO/requirements.txt
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
```

Train the detector, evaluate it, and run it on window images:

```bash
DATA=rebuild-v2/configs/loc_hard_dicc.yaml      # set the three paths to your copy of the benchmark
python train.py --weights '' --cfg Adaptive-LightYolo-SSO/cfg/wsn_yolo.yaml --data $DATA --hyp data/hyp.wsn.yaml --img-size 640 640 --batch-size 16 --epochs 100 --noautoanchor
python test.py --weights runs/train/exp/weights/best.pt --data $DATA --task test --img-size 640
python detect.py --weights runs/train/exp/weights/best.pt --source <folder of window images> --img-size 640
```

Recompute the held-out results from the stored scores (CPU, no detector run):

```bash
A=Adaptive-LightYolo-SSO; MAN=rebuild-v2/data/benchmarks/loc_hard/manifest.csv
python $A/src/heldout_calibration.py --scores $A/results/heldout_scores.pkl.gz --raw $A/results/raw_scores.npz --manifest $MAN --out heldout_calibration.json
python $A/src/detection_rule.py      --scores $A/results/heldout_scores.pkl.gz --raw $A/results/raw_scores.npz --manifest $MAN --out detection_rule.json
```

Run the experiments from the start (the SLURM headers and the environment name are specific to our cluster):

1. Generate the benchmark and train the three WSN-YOLO seeds as described in LightYolo-SSO.
2. `slurm/main.sbatch`: features, backbone gates, baselines, and corruptions.
3. `slurm/gate_controls.sbatch`, `slurm/heldout_scores.sbatch`, `slurm/shifted_detector.sbatch`, and the two low-resolution jobs.
4. Raw-signal gates: [`raw_gate/README.md`](raw_gate/README.md).
5. Raspberry Pi 4: [`raspberry_pi/README.md`](raspberry_pi/README.md).

## Citation

> M. H. Masum and B. Raj, "Calibrated Early Exit for Fault Localisation on Sensor Network Gateways," 2026.

## Acknowledgment

Supported by the Universiti Malaya Research Excellence Grant (UMREG) under Grant UMREG010-2024. WSN-YOLO builds on [YOLOv7](https://github.com/WongKinYiu/yolov7).

## License

MIT, see [`LICENSE`](LICENSE). `train.py`, `test.py`, `detect.py`, `models/`, and `utils/` come from YOLOv7 and remain under its GPL-3.0 license.
