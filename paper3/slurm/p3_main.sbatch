#!/bin/bash
#SBATCH --job-name=p3_main
#SBATCH --partition=gpu-titan,gpu-v100s
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# Paper 3 main analysis on the three trained WSN-YOLO seeds from Paper 2 (no detector training here).
#  1. one frozen pass per seed: exit-layer features + detections   (p3_extract.py)
#  2. the same pass on corrupted test windows (packet loss, one modality missing)
#  3. the external-cascade baseline (MobileNetV3-Small gate, 3 seeds)   (p3_cascade.py)
#  4. gates, budgets, policies, prevalence, nodes, corruptions        (p3_gate.py)
#  5. the second sensor source, loc_lwsndr (2 modality bands)
# Submit from ~/yolov7_maidul:   sbatch paper3_kit/slurm/p3_main.sbatch      (about 2 to 3 hours)
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate yolov7_maidul
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs p3_out p3_results
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
K=paper3_kit
DATA=rebuild-v2/configs/loc_hard_dicc.yaml
W=(runs/frontier/sso_winner/weights/best.pt runs/frontier/sso_winner_s1/weights/best.pt runs/frontier/sso_winner_s2/weights/best.pt)
for w in "${W[@]}"; do [ -f "$w" ] || { echo "ERROR: missing $w"; exit 1; }; done
CORR="drop10 drop20 miss0 miss1 miss2 miss3"

for s in 0 1 2; do
  [ -f p3_out/loc_hard_s$s/test.pkl ] || python $K/p3_extract.py --weights ${W[$s]} --data $DATA --img 640 --bands 4 --out p3_out/loc_hard_s$s
  for c in $CORR; do
    [ -f p3_out/loc_hard_s${s}_$c/test.pkl ] || python $K/p3_extract.py --weights ${W[$s]} --data $DATA --img 640 --bands 4 \
        --splits test --corrupt $c --out p3_out/loc_hard_s${s}_$c
  done
done

[ -f p3_out/cascade_loc_hard/scores.npz ] || python $K/p3_cascade.py --data $DATA --seeds 3 --out p3_out/cascade_loc_hard

python $K/p3_gate.py --runs p3_out/loc_hard_s0 p3_out/loc_hard_s1 p3_out/loc_hard_s2 \
  --corruptions $(echo $CORR | tr ' ' ',') --nodes rebuild-v2/data/benchmarks/base_windows.npz \
  --cascade p3_out/cascade_loc_hard --out p3_results/loc_hard 2>&1 | tee p3_results/loc_hard_log.txt

# second sensor source (WSN-YOLO fine-tuned from loc_hard, as in Paper 2 Table VII)
LW=rebuild-v2/data/benchmarks/loc_lwsndr/dataset_abs.yaml
WL=runs/loc_lwsndr/loc_lwsndr_ssowin_tf/weights/best.pt
if [ -f "$WL" ]; then
  [ -f p3_out/lwsndr_s0/test.pkl ] || python $K/p3_extract.py --weights $WL --data $LW --img 640 --bands 2 --out p3_out/lwsndr_s0
  python $K/p3_gate.py --runs p3_out/lwsndr_s0 --head-seeds 3 --out p3_results/loc_lwsndr 2>&1 | tee p3_results/loc_lwsndr_log.txt
else
  echo "WARNING: $WL not found, loc_lwsndr skipped (tell Claude where the transfer weights are)"
fi
tar czf p3_results.tgz p3_results p3_out/res 2>/dev/null || tar czf p3_results.tgz p3_results
echo "DONE p3_main -> download p3_results.tgz"
