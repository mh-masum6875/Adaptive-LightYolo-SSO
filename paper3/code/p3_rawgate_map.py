"""mAP@0.5 of the full detector when the raw-signal gates release windows.

Uses the cached detector outputs that p3_extract.py already wrote (p3_out/loc_hard_s{0,1,2}/test.pkl),
so the detector is not run again. CPU only, about one minute.

Run from ~/yolov7_maidul on DICC:
  module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate yolov7_maidul
  export PYTHONPATH="$PWD/rebuild-v2:$PWD"
  python paper3_kit/p3_rawgate_map.py --released paper3_kit/rawgate_released_test_ids.json
Then send back the file it writes: p3_results/rawgate_map.json
"""
import argparse, json, os, pickle, sys
import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "paper3_kit"))
from p3_common import map_from

ap = argparse.ArgumentParser()
ap.add_argument("--released", default="paper3_kit/rawgate_released_test_ids.json")
ap.add_argument("--runs", default="p3_out/loc_hard_s0,p3_out/loc_hard_s1,p3_out/loc_hard_s2")
ap.add_argument("--img", type=int, default=640)
ap.add_argument("--nc", type=int, default=4)
ap.add_argument("--out", default="p3_results/rawgate_map.json")
a = ap.parse_args()

dec = json.load(open(a.released))
res = {"full": [], "cnn": [], "gb": []}
for run in a.runs.split(","):
    test = pickle.load(open(os.path.join(run, "test.pkl"), "rb"))
    ids = list(test["ids"])
    full = map_from(test["dets"], test["labels"], a.img, a.nc)["map50"]
    res["full"].append(full)
    for gate in ("cnn", "gb"):
        for seed, rel_ids in dec[gate].items():
            rel = set(rel_ids)
            missing = rel - set(ids)
            assert not missing, f"{len(missing)} released ids not in {run}"
            preds = [np.zeros((0, 6), np.float32) if i in rel else p for i, p in zip(ids, test["dets"])]
            m = map_from(preds, test["labels"], a.img, a.nc)["map50"]
            res[gate].append(m)
            print(f"{run} {gate} seed {seed}: full {full:.4f} gated {m:.4f}", flush=True)

summ = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
        for k, v in res.items()}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"runs": res, "summary": summ}, open(a.out, "w"), indent=1)
print(json.dumps(summ, indent=1))
print("wrote", a.out, "-> send this file to Claude")
