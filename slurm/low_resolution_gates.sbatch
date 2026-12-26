#!/bin/bash
#SBATCH --job-name=low_resolution_gates
#SBATCH --partition=gpu-titan,gpu-v100s
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# The gate on the reduced-input WSN-YOLO models from low_resolution_training.sbatch. Run after low_resolution_training has finished:
#   sbatch --dependency=afterok:<low_resolution_training job id> Adaptive-LightYolo-SSO/slurm/low_resolution_gates.sbatch
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate wsnyolo
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs gate_cache gate_results
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
K=Adaptive-LightYolo-SSO/src
DATA=rebuild-v2/configs/loc_hard_dicc.yaml
for SZ in 320 256; do
  RUNS=""
  for s in 0 1 2; do
    W=runs/low_resolution/sso_r${SZ}_s$s/weights/best.pt
    [ -f "$W" ] || { echo "skip $W (missing)"; continue; }
    [ -f gate_cache/loc_hard_r${SZ}_s$s/test.pkl ] || python $K/extract_features.py --weights $W --data $DATA --img $SZ --bands 4 \
        --out gate_cache/loc_hard_r${SZ}_s$s
    RUNS="$RUNS gate_cache/loc_hard_r${SZ}_s$s"
  done
  [ -n "$RUNS" ] && python $K/backbone_gate.py --runs $RUNS --cascade gate_cache/cascade_loc_hard \
      --nodes rebuild-v2/data/benchmarks/base_windows.npz --out gate_results/loc_hard_r$SZ 2>&1 | tee gate_results/loc_hard_r${SZ}_log.txt
done
tar czf gate_results_lowres.tgz gate_results/loc_hard_r* gate_cache/res
echo "DONE low_resolution_gates -> gate_results_lowres.tgz"
