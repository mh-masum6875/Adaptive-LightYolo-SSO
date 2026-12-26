#!/bin/bash
#SBATCH --job-name=low_resolution_training
#SBATCH --partition=gpu-titan,gpu-v100s
#SBATCH --qos=long
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-5%2
#SBATCH --output=logs/%x_%A_%a.out
# WSN-YOLO (Enhanced SSO winner, 0.333 M) at reduced input size.
# Same protocol as the WSN-YOLO study (from scratch, data/hyp.wsn.yaml, 100 epochs, batch 16, --noautoanchor),
# only the input size changes. Anchors are scaled by size/640 so they match the smaller objects.
#   tasks 0-2: 320 px, seeds 0,1,2      tasks 3-5: 256 px, seeds 0,1,2
# Submit from the LightYolo-SSO root:   sbatch Adaptive-LightYolo-SSO/slurm/low_resolution_training.sbatch
set -e
module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate wsnyolo
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs gate_cache/res
export PYTHONPATH="$PWD/rebuild-v2:$PWD"
DATA=rebuild-v2/configs/loc_hard_dicc.yaml
HYP=data/hyp.wsn.yaml
[ -f train_seed.py ] || sed 's/init_seeds(2 + rank)/init_seeds(int(os.environ.get("WSN_SEED", "0")) + 2 + rank)/' train.py > train_seed.py
grep -q 'WSN_SEED' train_seed.py || { echo "ERROR: seed patch failed"; exit 1; }

T=$SLURM_ARRAY_TASK_ID
SIZES=(320 320 320 256 256 256); SEEDS=(0 1 2 0 1 2)
SZ=${SIZES[$T]}; SD=${SEEDS[$T]}
CFG=frontier_archs/sso_winner_r${SZ}.yaml
python - "$SZ" <<'EOF'
import sys, yaml
sz = int(sys.argv[1]); f = sz / 640.0
c = yaml.safe_load(open("frontier_archs/sso_winner.yaml"))
c["anchors"] = [[round(v * f, 2) for v in row] for row in c["anchors"]]
yaml.safe_dump(c, open(f"frontier_archs/sso_winner_r{sz}.yaml", "w"), sort_keys=False, default_flow_style=None)
print("anchors", c["anchors"])
EOF
NAME=sso_r${SZ}_s${SD}
WSN_SEED=$SD python train_seed.py --weights '' --cfg $CFG --data $DATA --hyp $HYP \
  --epochs 100 --img-size $SZ $SZ --batch-size 16 --device 0 \
  --project runs/low_resolution --name $NAME --exist-ok --noautoanchor
python test.py --weights runs/low_resolution/$NAME/weights/best.pt --data $DATA --task test --img-size $SZ \
  --batch-size 16 --device 0 --verbose --project runs/test_split --name $NAME --exist-ok 2>&1 | tee gate_cache/res/test_$NAME.txt
cp runs/low_resolution/$NAME/results.txt gate_cache/res/results_$NAME.txt
echo "DONE low_resolution_training task $T ($NAME)"
