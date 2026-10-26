#!/bin/bash
#SBATCH --job-name=p3_lowres
#SBATCH --partition=gpu-titan,gpu-v100s
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Paper 3: the gate on top of the reduced-input WSN-YOLO models from p3_res.sbatch, so the paper can
# show whether input reduction and early exit add up. Run after p3_res has finished:
#   sbatch --dependency=afterok:<p3_res job id> paper3_kit/slurm/p3_lowres.sbatch
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate yolov7_maidul
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs p3_out p3_results
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
K=paper3_kit
DATA=rebuild-v2/configs/loc_hard_dicc.yaml
for SZ in 320 256; do
  RUNS=""
  for s in 0 1 2; do
    W=runs/p3_res/sso_r${SZ}_s$s/weights/best.pt
    [ -f "$W" ] || { echo "skip $W (missing)"; continue; }
    [ -f p3_out/loc_hard_r${SZ}_s$s/test.pkl ] || python $K/p3_extract.py --weights $W --data $DATA --img $SZ --bands 4 \
        --out p3_out/loc_hard_r${SZ}_s$s
    RUNS="$RUNS p3_out/loc_hard_r${SZ}_s$s"
  done
  [ -n "$RUNS" ] && python $K/p3_gate.py --runs $RUNS --cascade p3_out/cascade_loc_hard \
      --nodes rebuild-v2/data/benchmarks/base_windows.npz --out p3_results/loc_hard_r$SZ 2>&1 | tee p3_results/loc_hard_r${SZ}_log.txt
done
tar czf p3_results_lowres.tgz p3_results/loc_hard_r* p3_out/res
echo "DONE p3_lowres -> download p3_results_lowres.tgz"
