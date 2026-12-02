"""Paper 3 on the Raspberry Pi 4: the raw-signal gate with thresholds set on one calibration half of the test split
(the first of the 200 held-out cuts), streamed on the other half only.

  gb_win   window rule, k = 3 of the 331 faulty calibration windows
  gb_det   detection rule (5), eps = 1%
Both thresholds are in detrule_config.json, computed on a PC from the calibration half; the gate is the same C gate
(libgb.so) as in p3_pi_round3.py, so its decisions are bit-identical to the PC's.

Per window the timed path is as in p3_pi_round3.py: gate on the scaled readings; if released stop, else render,
resize with OpenCV, full detector, NMS. Streams: 400 windows drawn from the evaluation half at 45%, 10%, and 1%
faulty windows, three policies (full, gb_win, gb_det), three repeats with the policy order rotated. No power logging.

  source ~/wp4env/bin/activate
  nohup python p3_pi_detrule.py > run_detrule.out 2>&1 &      # about 20 minutes
Results are appended to round3/pi_detrule_results.json.
"""
import json, os, time
import numpy as np
import p3_pi_round3 as base

HERE = os.path.dirname(os.path.abspath(__file__))
POL = ("full", "gb_win", "gb_det")


class DetPolicies(base.Policies):
    def __init__(self, cfg, thr):
        super().__init__(cfg); self.thr = thr

    def run(self, policy, raw):
        if policy == "full":
            return base.Policies.run(self, "full", raw)
        if self.gb(raw) < self.thr[policy]:
            return np.zeros((0, 6), np.float32), 1
        return base.nms(self.full.run(None, {"images": base.to_input(raw, self.size)})[0]), 0


def main():
    cfg = json.load(open(os.path.join(base.PACK, "gate_config.json")))
    cfg.update(json.load(open(os.path.join(HERE, "round3_config.json"))))
    dc = json.load(open(os.path.join(HERE, "detrule_config.json")))
    z = np.load(os.path.join(HERE, "raw_test.npz"))
    ids, raw, y = list(z["ids"]), np.ascontiguousarray(z["raw"]), z["faulty"].astype(bool)
    ev = np.array([i in set(dc["eval_ids"]) for i in ids])
    P = DetPolicies(cfg, dc["thresholds_det"])
    import onnxruntime, cv2
    R = dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), onnxruntime=onnxruntime.__version__, opencv=cv2.__version__,
             thresholds=dc["thresholds_det"], pi=base.pi_state())
    # decisions on the evaluation half
    E = np.where(ev)[0]; dec = {}
    for pol in ("gb_win", "gb_det"):
        rel = np.array([P.run(pol, raw[i])[1] > 0 for i in E])
        dec[pol] = dict(release_clean=float(rel[~y[E]].mean()), release_faulty=float(rel[y[E]].mean()),
                        released_ids=[ids[i] for i, r_ in zip(E, rel) if r_])
        print(f"check {pol}: released {100 * rel[~y[E]].mean():.1f}% of fault-free and {int(rel[y[E]].sum())} of "
              f"{int(y[E].sum())} faulty evaluation windows", flush=True)
    R["check"] = dec
    # paired streams on the evaluation half
    out, lists = [], {}
    yE = y[E]
    for p in (0.45, 0.10, 0.01):
        rng = np.random.default_rng(int(p * 1000) + 11)
        F, C = E[yE], E[~yE]; nf = int(round(p * 400))
        idx = np.concatenate([rng.choice(F, nf, replace=True), rng.choice(C, 400 - nf, replace=True)]); rng.shuffle(idx)
        lists[p] = idx
    for rep in range(3):
        order = POL[rep % 3:] + POL[:rep % 3]
        for p, idx in lists.items():
            for pol in order:
                for i in idx[:5]:
                    P.run(pol, raw[i])
                st0 = base.pi_state(); lat, cnt = [], [0, 0, 0]
                t0 = time.perf_counter()
                for i in idx:
                    a = time.perf_counter(); _, k_ = P.run(pol, raw[i]); lat.append(time.perf_counter() - a); cnt[k_] += 1
                dur = time.perf_counter() - t0; lat = np.array(lat) * 1000.0
                row = dict(rep=rep, prevalence=p, policy=pol, n=len(idx), mean_ms=float(lat.mean()), median_ms=float(np.median(lat)),
                           p95_ms=float(np.percentile(lat, 95)), released_share=(cnt[1] + cnt[2]) / len(idx), path_counts=cnt,
                           duration_s=dur, state_before=st0, state_after=base.pi_state())
                out.append(row)
                print(f"rep {rep} p {p:.2f} {pol:7s} {row['mean_ms']:6.1f} ms/window  released {row['released_share']:.3f}  "
                      f"{row['state_after'].get('temp')}", flush=True)
                time.sleep(20)
    R["stream"] = out
    os.makedirs(base.OUTD, exist_ok=True)
    path = os.path.join(base.OUTD, "pi_detrule_results.json")
    allr = json.load(open(path)) if os.path.exists(path) else []
    allr.append(R); json.dump(allr, open(path, "w"), indent=1)
    print("appended to", path, "-> send this file to Claude")


if __name__ == "__main__":
    main()
