# Paper 3 run sheet: gated WSN-YOLO (early exit)

The short version is STEPS.md. This file is the reference.

Paper 3 trains **no new detector** for its main results. It reuses the three Paper 2 WSN-YOLO seeds and adds a small gate on top.
Only the reduced-input baseline (Table V) trains new detectors.

Everything runs from `~/yolov7_maidul` on DICC, like the Paper 2 jobs.

## 0. Upload (once)

Upload the whole `paper3_kit` folder to `~/yolov7_maidul/paper3_kit`.

These paths are already on DICC from Paper 2 (checked against PROJECT_STATUS.md). The jobs stop with a clear message if one is missing.

| What | Path on DICC |
|---|---|
| WSN-YOLO seeds 0, 1, 2 | `runs/frontier/sso_winner/weights/best.pt`, `runs/frontier/sso_winner_s1/...`, `runs/frontier/sso_winner_s2/...` |
| LWSNDR transfer model | `runs/loc_lwsndr/loc_lwsndr_ssowin_tf/weights/best.pt` |
| Architecture | `frontier_archs/sso_winner.yaml` |
| Data | `rebuild-v2/configs/loc_hard_dicc.yaml`, `rebuild-v2/data/benchmarks/loc_lwsndr/dataset_abs.yaml` |
| Node ids | `rebuild-v2/data/benchmarks/base_windows.npz` |
| Hyperparameters | `data/hyp.wsn.yaml` |

## 1. DICC jobs (GPU)

```bash
cd ~/yolov7_maidul
mkdir -p logs
sbatch paper3_kit/slurm/p3_main.sbatch            # main analysis, about 2-4 h, no training of detectors
R=$(sbatch --parsable paper3_kit/slurm/p3_res.sbatch)        # WSN-YOLO at 320 and 256 px, 6 trainings, 2 at a time
sbatch --dependency=afterok:$R paper3_kit/slurm/p3_lowres.sbatch   # gate on the 320/256 models, starts by itself
```

`p3_main` and `p3_res` can run at the same time.

When each job finishes, the last line of its log says which file to download:

- `p3_results.tgz` (from p3_main)
- `p3_results_lowres.tgz` (from p3_lowres)

**Quick check before you send them:** `tail -40 p3_results/loc_hard.txt` should show a table of exits and a line `chosen exit: layer ..`.

## 2. Export for the Pi (DICC login node, CPU, 2 minutes)

```bash
cd ~/yolov7_maidul
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate yolov7_maidul
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
python paper3_kit/p3_export_onnx.py --gate p3_results/loc_hard_gate.pt \
    --data rebuild-v2/configs/loc_hard_dicc.yaml --out p3_pi
# cascade baseline: only if p3_out/cascade_loc_hard/mobilenetv3s_gate.onnx is missing (GPU node could not export)
python paper3_kit/p3_cascade.py --data rebuild-v2/configs/loc_hard_dicc.yaml --out p3_out/cascade_loc_hard --export-only
cp p3_out/cascade_loc_hard/mobilenetv3s_gate.onnx p3_pi/
tar czf p3_pi.tgz p3_pi
```

The export prints two `max abs diff` lines (stage A+B against the full model, in PyTorch and in ONNX). Both should be 0 or below 1e-4. If either is larger, stop and send the output.

## 3. Raspberry Pi 4 (needs a working INA219)

Copy `p3_pi.tgz` and `paper3_kit/p3_pi_measure.py` to `~/wp4` on the Pi, next to `measure_pi.py`. Then:

```bash
cd ~/wp4 && tar xzf p3_pi.tgz && source ~/wp4env/bin/activate
python p3_pi_measure.py --pack p3_pi --mode stages --ina219                               # about 10 min
python p3_pi_measure.py --pack p3_pi --mode stream --ina219 --prevalence 0.45,0.10,0.01   # about 15 min
```

Use the same setup as Paper 2 round 2: 5 V supply, Wi-Fi on, no other programs, Pi idle for a minute before you start.

If the INA219 still is not available, run both commands **without** `--ina219` now; latency alone already answers the main question. Run them again with energy once the sensor works.

Send back `p3_pi/pi_results.json`.

## 4. Outputs

1. `p3_results.tgz`
2. `p3_results_lowres.tgz`
3. `p3_pi/pi_results.json`
4. The printed `max abs diff` lines from step 2

Put the files in `paper3/results/`. Every number in the paper is computed from these files.

## 5. Second-round analyses (DICC, after step 1; no detector is trained)

Upload `code/p3_round2.py`, `code/p3_twostage.py`, `code/rawgate_released_test_ids.json`, and
`code/window_fault_types.json` to `~/yolov7_maidul/paper3_kit/`. The two JSON files come from `raw_gates/` (see its README).

```bash
cd ~/yolov7_maidul
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate yolov7_maidul
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
python paper3_kit/p3_round2.py --runs p3_out/loc_hard_s0 p3_out/loc_hard_s1 p3_out/loc_hard_s2 \
    --released paper3_kit/rawgate_released_test_ids.json --types paper3_kit/window_fault_types.json \
    --out p3_results/round2_loc_hard.json
python paper3_kit/p3_twostage.py --runs p3_out/loc_hard_s0 p3_out/loc_hard_s1 p3_out/loc_hard_s2 \
    --data rebuild-v2/configs/loc_hard_dicc.yaml --types paper3_kit/window_fault_types.json \
    --out p3_results/twostage_loc_hard.json
```

Both run on a CPU partition or a GPU node. They need scikit-learn
(`pip install scikit-learn` in the environment).

## 6. Third-round analyses (DICC, CPU, about 10 minutes; no detector is trained)

```bash
sbatch paper3_kit/slurm/p3_round3.sbatch          # writes p3_results/round3_loc_hard.pkl.gz
```
Then, locally (one scikit-learn version for every gradient-boosting number):
```bash
cd paper3/raw_gates && python raw_scores.py raw_data ../results/raw_scores.npz && cd ../..
python paper3/code/p3_round3_local.py --round3 paper3/results/round3_loc_hard_scores.pkl.gz \
    --raw paper3/results/raw_scores.npz --manifest paper3/raw_gates/raw_data/manifest.csv --out paper3/results/round3_local.json
```

## What each script does

| Script | Role |
|---|---|
| `p3_common.py` | Loader, labels, corruptions, mAP (copied from yolov7 `test.py` matching), AUROC, Neyman-Pearson threshold |
| `p3_extract.py` | One frozen pass per detector. Saves pooled features at layers 14/21/28/37 and the final detections |
| `p3_cascade.py` | External-cascade baseline: a MobileNetV3-Small window classifier (3 seeds) |
| `p3_gate.py` | Trains every gate (4 exits x 6 poolings x 3 head seeds per detector seed), then the budgets, policies, prevalence, per-node and corruption analyses. Writes `<out>.json`, `.txt` and `_gate.pt` |
| `p3_export_onnx.py` | Full graph plus a two-part graph (backbone + gate / rest of the network) for the Pi, checked against PyTorch |
| `p3_pi_measure.py` | Pi latency and energy per stage, and per window in streams at 45%, 10% and 1% faulty windows |
| `p3_rawgate_map.py` | First-round version of the RAW section of `p3_round2.py` (mAP when the raw-signal gates release windows) |
| `p3_round2.py` | RAW: mAP and lost detections of the raw-signal gates; IND: gate fitted and selected on the training split, threshold on validation; LOFO: band gate with one fault type held out |
| `p3_twostage.py` | Two-stage exit: gradient-boosting pre-gate on the raw signal, then the band gate, one shared budget (MAIN, IND, LOFO) |
| `../raw_gates/` | Raw-signal gates (1D-CNN, multilayer perceptron, gradient boosting) and the C version of the gradient-boosting gate; see its README |
