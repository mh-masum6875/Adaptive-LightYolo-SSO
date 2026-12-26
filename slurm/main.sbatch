#!/bin/bash
#SBATCH --job-name=main
#SBATCH --partition=gpu-titan,gpu-v100s
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# Main analysis on the three trained WSN-YOLO seeds of LightYolo-SSO (no detector training here).
#  1. one frozen pass per seed: exit-layer features + detections   (extract_features.py)
#  2. the same pass on corrupted test windows (packet loss, one modality missing)
#  3. the external-cascade baseline (MobileNetV3-Small gate, 3 seeds)   (external_cascade.py)
#  4. gates, budgets, policies, prevalence, nodes, corruptions        (backbone_gate.py)
#  5. the second sensor source, loc_lwsndr (2 modality bands)
# Submit from the LightYolo-SSO root:   sbatch Adaptive-LightYolo-SSO/slurm/main.sbatch      (about 2 to 3 hours)
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate wsnyolo
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs gate_cache gate_results
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
K=Adaptive-LightYolo-SSO/src
DATA=rebuild-v2/configs/loc_hard_dicc.yaml
W=(runs/frontier/sso_winner/weights/best.pt runs/frontier/sso_winner_s1/weights/best.pt runs/frontier/sso_winner_s2/weights/best.pt)
for w in "${W[@]}"; do [ -f "$w" ] || { echo "ERROR: missing $w"; exit 1; }; done
CORR="drop10 drop20 miss0 miss1 miss2 miss3"

for s in 0 1 2; do
  [ -f gate_cache/loc_hard_s$s/test.pkl ] || python $K/extract_features.py --weights ${W[$s]} --data $DATA --img 640 --bands 4 --out gate_cache/loc_hard_s$s
  for c in $CORR; do
    [ -f gate_cache/loc_hard_s${s}_$c/test.pkl ] || python $K/extract_features.py --weights ${W[$s]} --data $DATA --img 640 --bands 4 \
        --splits test --corrupt $c --out gate_cache/loc_hard_s${s}_$c
  done
done

[ -f gate_cache/cascade_loc_hard/scores.npz ] || python $K/external_cascade.py --data $DATA --seeds 3 --out gate_cache/cascade_loc_hard

python $K/backbone_gate.py --runs gate_cache/loc_hard_s0 gate_cache/loc_hard_s1 gate_cache/loc_hard_s2 \
  --corruptions $(echo $CORR | tr ' ' ',') --nodes rebuild-v2/data/benchmarks/base_windows.npz \
  --cascade gate_cache/cascade_loc_hard --out gate_results/loc_hard 2>&1 | tee gate_results/loc_hard_log.txt

# second sensor source (WSN-YOLO fine-tuned from loc_hard)
LW=rebuild-v2/data/benchmarks/loc_lwsndr/dataset_abs.yaml
WL=runs/loc_lwsndr/loc_lwsndr_ssowin_tf/weights/best.pt
if [ -f "$WL" ]; then
  [ -f gate_cache/lwsndr_s0/test.pkl ] || python $K/extract_features.py --weights $WL --data $LW --img 640 --bands 2 --out gate_cache/lwsndr_s0
  python $K/backbone_gate.py --runs gate_cache/lwsndr_s0 --head-seeds 3 --out gate_results/loc_lwsndr 2>&1 | tee gate_results/loc_lwsndr_log.txt
else
  echo "WARNING: $WL not found, loc_lwsndr skipped"
fi
tar czf gate_results.tgz gate_results gate_cache/res 2>/dev/null || tar czf gate_results.tgz gate_results
echo "DONE main -> gate_results.tgz"
