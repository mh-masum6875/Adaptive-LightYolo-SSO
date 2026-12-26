# -*- coding: utf-8 -*-
"""Gate on IBRL windows that FAILED the WSN-FaultBench stability screen (no injected faults).

The benchmark keeps a window only if every modality has SD <= 5 and range <= 15 grey levels. Real fault-free
streams vary more than that (daylight, people, HVAC). This script cuts the IBRL record into the same
64-sample windows, keeps the ones the screen REJECTED, renders them exactly like the benchmark, and runs the
exported Pi graphs (detector seed 0, gate seed 0): stageA_gate.onnx gives the gate's fault probability and
full.onnx the full detector's output. No labels exist for these windows, so the result is a release rate and a
detector alarm rate, not an error rate. The 808 fault-free test windows of loc_hard are scored the same way as a
reference.

usage: python unscreened_windows.py --raw data.txt --base base_windows.npz --pack pi_pack --test-windows pi_windows
       --n 3000 --out unscreened.json
"""
import argparse, csv, json, os, sys
import numpy as np
import cv2
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))


def to_x(g256):
    g = cv2.resize(g256, (640, 640), interpolation=cv2.INTER_LINEAR)      # extract_features.py rule (img > 256)
    return np.ascontiguousarray(np.repeat(g[None], 3, 0).astype(np.float32)[None] / 255.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--rebuild", required=True, help="rebuild-v2 folder (for src.injection)")
    ap.add_argument("--pack", required=True); ap.add_argument("--test-windows", required=True)
    ap.add_argument("--n", type=int, default=3000); ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.rebuild)
    from src.injection import ibrl
    from src.injection.encode import window_to_image

    z = np.load(a.base)
    params = {m: tuple(z["norm"][i]) for i, m in enumerate(ibrl.MODALITIES)}   # the benchmark's own normalisation
    df = ibrl.normalize(ibrl.load_raw(a.raw), params)
    rej, nodes, n_all, n_clean = [], [], 0, 0
    for node, i, win in ibrl.windows_per_node(df):
        n_all += 1
        if ibrl.is_clean(win):
            n_clean += 1
        else:
            rej.append(win); nodes.append(node)
    rej = np.stack(rej); nodes = np.array(nodes)
    print(f"windows {n_all}, passed screen {n_clean}, rejected {len(rej)}", flush=True)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(rej), size=min(a.n, len(rej)), replace=False)

    cfg = json.load(open(os.path.join(a.pack, "gate_config.json"))); thr = float(cfg["threshold"])
    so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
    sa = ort.InferenceSession(os.path.join(a.pack, "stageA_gate.onnx"), so, providers=["CPUExecutionProvider"])
    sf = ort.InferenceSession(os.path.join(a.pack, "full.onnx"), so, providers=["CPUExecutionProvider"])

    def score(g):
        x = to_x(g)
        p = float(sa.run(["p_fault"], {"images": x})[0][0])
        o = sf.run(["output"], {"images": x})[0][0]
        s = float((o[:, 4:5] * o[:, 5:]).max())
        return p, s

    # which modalities fail the screen, and how far
    sd = rej[pick].std(1); rg = rej[pick].max(1) - rej[pick].min(1)
    fail = (sd > ibrl.STD_MAX) | (rg > ibrl.RANGE_MAX)                      # n x 4
    P, S = [], []
    for k, wi in enumerate(pick):
        p, s = score(window_to_image(rej[wi]))
        P.append(p); S.append(s)
        if k % 500 == 0:
            print(f"  {k}/{len(pick)}", flush=True)
    P, S = np.array(P), np.array(S)
    rel = P < thr; alarm = S >= a.conf
    R = dict(n_windows=n_all, n_passed=n_clean, n_rejected=int(len(rej)), n_scored=int(len(pick)), threshold=thr,
             conf=a.conf, release=float(rel.mean()), detector_alarm=float(alarm.mean()),
             release_among_no_alarm=float(rel[~alarm].mean()) if (~alarm).any() else None,
             release_among_alarm=float(rel[alarm].mean()) if alarm.any() else None,
             share_failing_by_modality={m: float(fail[:, i].mean()) for i, m in enumerate(ibrl.MODALITIES)},
             n_failing_modalities={str(k): float((fail.sum(1) == k).mean()) for k in (1, 2, 3, 4)},
             release_by_n_failing={str(k): float(rel[fail.sum(1) == k].mean()) for k in (1, 2, 3, 4) if (fail.sum(1) == k).any()},
             release_light_only=float(rel[fail[:, 2] & (fail.sum(1) == 1)].mean()) if (fail[:, 2] & (fail.sum(1) == 1)).any() else None)
    # reference: fault-free and faulty loc_hard test windows through the same path
    lab = list(csv.DictReader(open(os.path.join(a.test_windows, "labels.csv"))))
    ref = {"0": [], "1": []}
    for r in lab:
        g = cv2.imread(os.path.join(a.test_windows, r["id"] + ".png"), cv2.IMREAD_GRAYSCALE)
        ref[r["faulty"]].append(score(g))
    for k, nm in (("0", "test_fault_free"), ("1", "test_faulty")):
        v = np.array(ref[k]); R[nm] = dict(n=len(v), release=float((v[:, 0] < thr).mean()),
                                            detector_alarm=float((v[:, 1] >= a.conf).mean()))
    json.dump(R, open(a.out, "w"), indent=1); print(json.dumps(R, indent=1))
    np.savez_compressed(a.out.replace(".json", "_scores.npz"), p=P, s=S, fail=fail, nodes=nodes[pick])


if __name__ == "__main__":
    main()
