"""Per-window gate scores for held-out calibration, and the shifted-region control (no detector is trained).

  SCORES  per-window validation and test scores of the band gate (layer 21, band average+max, 64 hidden units) and
          of the capacity-matched global gate (global average+max, 256 hidden units), for 3 detector seeds x 3 gate
          seeds, so that a threshold can be set on windows that took no part in training or choosing the detector or
          the gate (one half of the test split), and the other half used only for evaluation
  SHIFT   aligned against shifted band pooling, same tensor, regions, statistics, and parameters: the layer-21 maps
          (40 rows, 10 per sensor band) are rolled by 0, 3, or 5 rows (half a band) before pooling into 4 row regions
          (average and maximum), and the same gate is trained on each; shift 0 reproduces the band pooling
  EXPORT  test ids, labels, and detections, and validation labels, for the local analysis (heldout_calibration.py)

Run from the LightYolo-SSO root (GPU used if present, CPU works):
  module purge; module load miniconda; eval "$(conda shell.bash hook)"; conda activate wsnyolo
  export PYTHONPATH="$PWD/rebuild-v2:$PWD"
  python Adaptive-LightYolo-SSO/src/heldout_scores.py --runs gate_cache/loc_hard_s0 gate_cache/loc_hard_s1 gate_cache/loc_hard_s2 \
      --data rebuild-v2/configs/loc_hard_dicc.yaml --out gate_results/heldout_scores.pkl.gz
"""
from __future__ import annotations
import argparse, gzip, json, os, pickle, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_common import auroc, split_image_paths, window_id
from backbone_gate import load_run, predict
from gate_controls import train_gate, pool2
from extract_features import load_model, preprocess

L = 21
SHIFTS = (0, 3, 5)


def shifted_features(weights, data, img, bands, dev, batch):
    """Average and maximum over 4 row regions of the layer-L map after rolling it by s rows."""
    model = load_model(weights, dev)
    store = {}
    h = model.model[L].register_forward_hook(lambda _m, _i, o: store.__setitem__("f", o))
    out = {}
    for split in ("train", "val", "test"):
        paths = split_image_paths(data, split)
        ids, feats = [], {s: ([], []) for s in SHIFTS}
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            x = torch.from_numpy(np.stack([preprocess(p, img, "none", bands) for p in chunk])).to(dev)
            with torch.no_grad():
                model(x)
                f = store["f"].float()
                for s in SHIFTS:
                    g = torch.roll(f, shifts=s, dims=2)
                    feats[s][0].append(F.adaptive_avg_pool2d(g, (bands, 1))[..., 0].cpu().numpy())
                    feats[s][1].append(F.adaptive_max_pool2d(g, (bands, 1))[..., 0].cpu().numpy())
            ids += [window_id(p) for p in chunk]
        out[split] = dict(ids=ids, X={s: np.concatenate([np.concatenate(feats[s][0]).reshape(len(ids), -1),
                                                         np.concatenate(feats[s][1]).reshape(len(ids), -1)], 1)
                                     for s in SHIFTS})
        print(f"  shift features {split}: {len(ids)} windows", flush=True)
    h.remove()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--skip-shift", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))))
    t0 = time.time()
    R = dict(layer=L, shifts=list(SHIFTS), runs=[], device=dev)
    for d in a.runs:
        meta, r = load_run(d)
        img, bands = int(meta["img"]), int(meta["bands"])
        run = dict(dir=d, weights=meta["weights"], img=img, nc=int(meta["nc"]),
                   cum_gflops=meta["cum_gflops"], total_gflops=float(meta["total_gflops"]),
                   channels=meta["channels"], hw=meta["hw"],
                   val_ids=list(r["val"]["ids"]), val_y=np.asarray(r["val"]["y"], np.int8),
                   test_ids=list(r["test"]["ids"]), test_y=np.asarray(r["test"]["y"], np.int8),
                   test_labels=r["test"]["labels"], test_dets=r["test"]["dets"], scores={}, auroc={})
        ytr, yva, yte = (np.asarray(r[s]["y"]).astype(int) for s in ("train", "val", "test"))
        for pool, hidden in (("band_avgmax", 64), ("gap_gmp", 256)):
            Xtr, Xva, Xte = (pool2(r[s], L, pool) for s in ("train", "val", "test"))
            for hs in range(a.head_seeds):
                net, mu, sd = train_gate(Xtr, ytr, Xva, yva, hs, hidden, dev=dev)
                pv, pt = predict(net, mu, sd, Xva, dev), predict(net, mu, sd, Xte, dev)
                key = f"{pool}_h{hidden}|{hs}"
                run["scores"][key] = (pv.astype(np.float32), pt.astype(np.float32))
                run["auroc"][key] = auroc(yte, pt)
                print(f"{d} {key}: test AUROC {run['auroc'][key]:.4f}", flush=True)
        if not a.skip_shift:
            S = shifted_features(meta["weights"], a.data, img, bands, dev, a.batch)
            for s_ in ("train", "val", "test"):
                assert S[s_]["ids"] == list(r[s_]["ids"]), f"window order differs in {s_}"
            ref = pool2(r["test"], L, "band_avgmax")
            run["shift0_max_abs_diff"] = float(np.abs(S["test"]["X"][0] - ref).max())
            print(f"  shift 0 against cached band features: max |diff| {run['shift0_max_abs_diff']:.4g}", flush=True)
            for s in SHIFTS:
                for hs in range(a.head_seeds):
                    net, mu, sd = train_gate(S["train"]["X"][s], ytr, S["val"]["X"][s], yva, hs, 64, dev=dev)
                    pv, pt = predict(net, mu, sd, S["val"]["X"][s], dev), predict(net, mu, sd, S["test"]["X"][s], dev)
                    key = f"shift{s}_h64|{hs}"
                    run["scores"][key] = (pv.astype(np.float32), pt.astype(np.float32))
                    run["auroc"][key] = auroc(yte, pt)
                    print(f"{d} {key}: test AUROC {run['auroc'][key]:.4f}", flush=True)
        R["runs"].append(run)
        del r
    R["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with gzip.open(a.out, "wb") as f:
        pickle.dump(R, f, protocol=4)
    summ = {k: float(np.mean([run["auroc"][k] for run in R["runs"]])) for k in R["runs"][0]["auroc"]}
    json.dump(dict(auroc_test=summ, runtime_s=R["runtime_s"]), open(a.out.replace(".pkl.gz", "_summary.json"), "w"), indent=1)
    print("saved", a.out, "runtime", R["runtime_s"], "s")


if __name__ == "__main__":
    main()
