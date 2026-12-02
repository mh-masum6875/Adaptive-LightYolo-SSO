#!/bin/bash
#SBATCH --job-name=p3_round3
#SBATCH --partition=cpu-epyc-genoa,cpu-epyc
#SBATCH --qos=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Paper 3 third-round analyses: per-window gate scores for independent calibration, and the shifted-band control.
# Submit from ~/yolov7_maidul:   sbatch paper3_kit/slurm/p3_round3.sbatch
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate yolov7_maidul
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs p3_results
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
K=paper3_kit
python $K/p3_round3.py --runs p3_out/loc_hard_s0 p3_out/loc_hard_s1 p3_out/loc_hard_s2 \
  --data rebuild-v2/configs/loc_hard_dicc.yaml --out p3_results/round3_loc_hard.pkl.gz 2>&1 | tee p3_results/round3_loc_hard_log.txt
echo "DONE p3_round3"
