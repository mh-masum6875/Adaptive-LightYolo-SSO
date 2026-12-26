#!/bin/bash
#SBATCH --job-name=heldout_scores
#SBATCH --partition=cpu-epyc-genoa,cpu-epyc
#SBATCH --qos=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Per-window gate scores for independent calibration, and the shifted-band control.
# Submit from the LightYolo-SSO root:   sbatch Adaptive-LightYolo-SSO/slurm/heldout_scores.sbatch
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate wsnyolo
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs gate_results
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
K=Adaptive-LightYolo-SSO/src
python $K/heldout_scores.py --runs gate_cache/loc_hard_s0 gate_cache/loc_hard_s1 gate_cache/loc_hard_s2 \
  --data rebuild-v2/configs/loc_hard_dicc.yaml --out gate_results/heldout_scores.pkl.gz 2>&1 | tee gate_results/heldout_scores_log.txt
echo "DONE heldout_scores"
