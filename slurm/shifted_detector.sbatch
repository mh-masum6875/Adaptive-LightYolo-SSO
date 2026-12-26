#!/bin/bash
#SBATCH --job-name=shifted_detector
#SBATCH --partition=gpu-titan,gpu-v100s
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
# WSN-YOLO retrained on a split that holds out
#   task 0: 11 whole nodes (node0)        task 1: the latest 30% of each node's windows (time)
# Same protocol as the WSN-YOLO study (Enhanced SSO winner, from scratch, data/hyp.wsn.yaml, 100 epochs, 640 px,
# batch 16, --noautoanchor, seed 0), then layer features, the band and global gates, and test detections.
# Submit from the LightYolo-SSO root (paths in the yaml files and splits are relative to it):   sbatch Adaptive-LightYolo-SSO/slurm/shifted_detector.sbatch
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate wsnyolo
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs gate_cache gate_results/shifted
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
NAMES=(node0 time)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
DATA=Adaptive-LightYolo-SSO/splits/$NAME.yaml
HYP=data/hyp.wsn.yaml
[ -f train_seed.py ] || { echo "ERROR: train_seed.py missing"; exit 1; }
grep -q 'WSN_SEED' train_seed.py || { echo "ERROR: train_seed.py has no seed patch"; exit 1; }
echo "start $NAME $(date)"
W=runs/shifted/$NAME/weights/best.pt
[ -f "$W" ] || WSN_SEED=0 python train_seed.py --weights '' --cfg frontier_archs/sso_winner.yaml --data $DATA --hyp $HYP \
  --epochs 100 --img-size 640 640 --batch-size 16 --device 0 \
  --project runs/shifted --name $NAME --exist-ok --noautoanchor
python test.py --weights $W --data $DATA --task test --img-size 640 --batch-size 16 --device 0 --verbose \
  --project runs/test_split --name shifted_$NAME --exist-ok 2>&1 | tee gate_results/shifted/test_$NAME.txt
cp runs/shifted/$NAME/results.txt gate_results/shifted/results_$NAME.txt
[ -f gate_cache/shifted_$NAME/test.pkl ] || python Adaptive-LightYolo-SSO/src/extract_features.py --weights $W --data $DATA --img 640 --bands 4 \
  --out gate_cache/shifted_$NAME
python Adaptive-LightYolo-SSO/src/heldout_scores.py --runs gate_cache/shifted_$NAME --data $DATA --skip-shift \
  --out gate_results/shifted/shifted_detector_$NAME.pkl.gz 2>&1 | tee gate_results/shifted/shifted_detector_${NAME}_log.txt
echo "DONE shifted_detector $NAME $(date) -> gate_results/shifted/shifted_detector_$NAME.pkl.gz"
