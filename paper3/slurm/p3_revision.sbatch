#!/bin/bash
#SBATCH --job-name=p3_revision
#SBATCH --partition=gpu-titan,gpu-v100s
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
# Paper 3 revision analyses on the feature caches that p3_main already wrote (p3_out/loc_hard_s0..2).
# No detector is run or trained. About 1 to 2 hours.
# Submit from ~/yolov7_maidul:   sbatch paper3_kit/slurm/p3_revision.sbatch
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate yolov7_maidul
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs p3_results
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
K=paper3_kit
for s in 0 1 2; do [ -f p3_out/loc_hard_s$s/test.pkl ] || { echo "ERROR: p3_out/loc_hard_s$s missing (p3_main caches)"; exit 1; }; done
python $K/p3_revision.py --runs p3_out/loc_hard_s0 p3_out/loc_hard_s1 p3_out/loc_hard_s2 \
  --data rebuild-v2/configs/loc_hard_dicc.yaml --gate p3_results/loc_hard_gate.pt \
  --out p3_results/revision_loc_hard 2>&1 | tee p3_results/revision_loc_hard_log.txt
tar czf p3_revision.tgz p3_results/revision_loc_hard*
echo "DONE p3_revision -> download p3_revision.tgz"
