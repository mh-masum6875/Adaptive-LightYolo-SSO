#!/bin/bash
#SBATCH --job-name=gate_controls
#SBATCH --partition=gpu-titan,gpu-v100s
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Threshold and pooling controls on the feature caches that main already wrote (gate_cache/loc_hard_s0..2).
# No detector is run or trained. About 1 to 2 hours.
# Submit from the LightYolo-SSO root:   sbatch Adaptive-LightYolo-SSO/slurm/gate_controls.sbatch
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate wsnyolo
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs gate_results
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
K=Adaptive-LightYolo-SSO/src
for s in 0 1 2; do [ -f gate_cache/loc_hard_s$s/test.pkl ] || { echo "ERROR: gate_cache/loc_hard_s$s missing (main caches)"; exit 1; }; done
python $K/gate_controls.py --runs gate_cache/loc_hard_s0 gate_cache/loc_hard_s1 gate_cache/loc_hard_s2 \
  --data rebuild-v2/configs/loc_hard_dicc.yaml --gate gate_results/loc_hard_gate.pt \
  --out gate_results/gate_controls_loc_hard 2>&1 | tee gate_results/gate_controls_loc_hard_log.txt
tar czf gate_controls.tgz gate_results/gate_controls_loc_hard*
echo "DONE gate_controls -> gate_controls.tgz"
