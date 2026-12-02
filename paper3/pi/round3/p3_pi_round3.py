"""Paper 3 on the Raspberry Pi 4, third round: the whole path from raw readings to fault boxes, for four exit
policies, in repeated paired streams with integrated energy.

Every window starts as its 4 x 64 raw readings (8-bit, as in WSN-FaultBench). The timed path per window is
  full       render the 256 x 256 window image, resize to 640 px with OpenCV (as in training), full detector, NMS
  band       render, resize, stage A (layers 0 to 21 + band gate); if released stop, else stage B, NMS
  gb         gradient-boosting gate on the raw readings (C, ctypes); if released stop, else render, resize, full, NMS
  twostage   gradient-boosting gate; if released stop, else render, resize, stage A; if released stop, else stage B, NMS
Nothing is cached between windows except the models. The thresholds are in round3_config.json.

Before timing, every one of the 1,470 test windows is run through the exact deployed path to report the release
decisions of each policy (no power logging).

Streams: for each prevalence (45%, 10%, 1% faulty), one fixed list of 400 test windows; each policy runs it once
per repeat, three repeats, with the policy order rotated every repeat. Power is sampled from the INA219 with a
timestamp; gross energy is the integral of power over the timed loop, net energy subtracts the median idle power
measured just before the run times the loop duration. Temperature and throttling flags are logged before and after.

  source ~/wp4env/bin/activate
  python p3_pi_round3.py --check            # decisions only, 2 to 3 minutes
  python p3_pi_round3.py --stream --ina219  # paired streams, about 40 minutes
Results are appended to round3/pi_round3_results.json.
"""
from __future__ import annotations
import argparse, ctypes, json, os, subprocess, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, "p3_pi")
OUTD = os.path.join(HERE, "round3")
POLICIES = ("full", "band", "gb", "twostage")


# ----------------------------------------------------------------- models and pre/post-processing
def sess(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def render(raw):
    """4 x 64 readings -> the benchmark's 256 x 256 grey window image (each reading a 64 x 4 block)."""
    return np.repeat(np.repeat(raw, 64, 0), 4, 1)


def to_input(raw, size):
    import cv2
    g = cv2.resize(render(raw), (size, size), interpolation=cv2.INTER_LINEAR)   # upscaling: yolov7 load_image rule
    return np.ascontiguousarray(np.repeat(g[None], 3, 0)[None].astype(np.float32) / 255.0)


def nms(pred, conf=0.25, iou=0.65):
    """yolov7 output (1, N, 5 + nc): confidence = objectness x class score, per-class NMS (class offset)."""
    import cv2
    p = pred[0]
    if p.shape[0] == 0:
        return np.zeros((0, 6), np.float32)
    cls_scores = p[:, 5:] * p[:, 4:5]
    c = cls_scores.argmax(1); s = cls_scores[np.arange(len(c)), c]
    k = s >= conf
    if not k.any():
        return np.zeros((0, 6), np.float32)
    b, s, c = p[k, :4], s[k], c[k]
    xyxy = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    off = xyxy + c[:, None] * 4096.0
    keep = cv2.dnn.NMSBoxes(np.concatenate([off[:, :2], off[:, 2:] - off[:, :2]], 1).tolist(), s.tolist(), conf, iou)
    keep = np.array(keep).reshape(-1).astype(int)
    return np.concatenate([xyxy[keep], s[keep, None], c[keep, None]], 1).astype(np.float32)


class Policies:
    def __init__(self, cfg):
        self.cfg = cfg; self.size = int(cfg["img"])
        self.full, self.sa, self.sb = (sess(os.path.join(PACK, f)) for f in ("full.onnx", "stageA_gate.onnx", "stageB.onnx"))
        self.bnames = cfg["stageB_inputs"]
        lib = ctypes.CDLL(os.path.join(HERE, "libgb.so"))
        lib.gb_score.restype = ctypes.c_double; lib.gb_score.argtypes = [ctypes.c_void_p]
        self.lib = lib
        t = cfg["thresholds"]; self.t_band, self.t_gb, self.t1, self.t2 = t["band"], t["gb"], t["twostage_gb"], t["twostage_band"]

    def gb(self, raw):
        return self.lib.gb_score(raw.ctypes.data)

    def band_score(self, raw):
        oa = self.sa.run(None, {"images": to_input(raw, self.size)})
        return float(np.asarray(oa[0]).reshape(-1)[0]), oa

    def run(self, policy, raw):
        """returns (boxes, path): path 0 = forwarded to the end, 1 = released by the raw-signal gate,
        2 = released by the backbone gate"""
        if policy == "full":
            return nms(self.full.run(None, {"images": to_input(raw, self.size)})[0]), 0
        if policy in ("gb", "twostage"):
            if self.gb(raw) < (self.t_gb if policy == "gb" else self.t1):
                return np.zeros((0, 6), np.float32), 1
            if policy == "gb":
                return nms(self.full.run(None, {"images": to_input(raw, self.size)})[0]), 0
        g, oa = self.band_score(raw)
        if g < (self.t_band if policy == "band" else self.t2):
            return np.zeros((0, 6), np.float32), 2
        return nms(self.sb.run(None, dict(zip(self.bnames, oa[1:])))[0]), 0


# ----------------------------------------------------------------- power
class Sampler(threading.Thread):
    """INA219 as in Paper 2 (0.1 ohm shunt, 128-sample averaging), each reading stored with its time."""
    def __init__(self):
        super().__init__(daemon=True)
        from ina219 import INA219
        self.ina = INA219(shunt_ohms=0.1, max_expected_amps=3.2, busnum=1)
        self.ina.configure(voltage_range=INA219.RANGE_16V, gain=INA219.GAIN_8_320MV,
                           bus_adc=INA219.ADC_128SAMP, shunt_adc=INA219.ADC_128SAMP)
        self.t, self.p, self.go = [], [], True
    def run(self):
        while self.go:
            try:
                w = self.ina.power() / 1000.0
                if 1.0 < w < 15.0:
                    self.t.append(time.perf_counter()); self.p.append(w)
            except Exception:
                pass
            time.sleep(0.005)
    def stop(self):
        self.go = False; self.join(timeout=1)


def idle_w(seconds=10.0):
    s = Sampler(); s.start(); time.sleep(seconds); s.stop()
    return float(np.median(s.p)) if s.p else None


def integrate(s, t0, t1):
    t, p = np.array(s.t), np.array(s.p)
    k = (t >= t0) & (t <= t1)
    if k.sum() < 2:
        return None, int(k.sum())
    tt = np.concatenate([[t0], t[k], [t1]]); pp = np.concatenate([[p[k][0]], p[k], [p[k][-1]]])
    return float(np.sum((pp[1:] + pp[:-1]) / 2 * np.diff(tt))), int(k.sum())      # joules


def pi_state():
    out = {}
    for k, cmd in (("temp", ["vcgencmd", "measure_temp"]), ("throttled", ["vcgencmd", "get_throttled"]),
                   ("arm_clock", ["vcgencmd", "measure_clock", "arm"])):
        try:
            out[k] = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        except Exception:
            out[k] = None
    return out


# ----------------------------------------------------------------- runs
def check(P, raw, y, ids):
    """release decisions on all test windows, and the latency of each path (no power logging)"""
    res = {}
    for pol in POLICIES:
        paths, lat = [], []
        for r in raw[:5]:
            P.run(pol, r)
        for r in raw:
            t0 = time.perf_counter(); paths.append(P.run(pol, r)[1]); lat.append((time.perf_counter() - t0) * 1000.0)
        paths, lat = np.array(paths), np.array(lat)
        rel = paths > 0
        res.setdefault("path_ms", {})[pol] = {str(k): dict(n=int((paths == k).sum()), mean=float(lat[paths == k].mean()),
                                                          median=float(np.median(lat[paths == k])))
                                             for k in (0, 1, 2) if (paths == k).any()}
        if pol == "full":
            print(f"check full      {lat.mean():6.1f} ms per window (whole path)", flush=True)
            continue
        res[pol] = dict(release_clean=float(rel[~y].mean()), release_faulty=float(rel[y].mean()),
                        released_faulty_n=int(rel[y].sum()), released_ids=[i for i, r_ in zip(ids, rel) if r_],
                        stage1_clean=float((paths[~y] == 1).mean()))
        print(f"check {pol:9s} released {100 * rel[~y].mean():5.1f}% of fault-free, "
              f"{int(rel[y].sum())} of {int(y.sum())} faulty", flush=True)
    t = []
    for _ in range(5):
        for r in raw:
            t0 = time.perf_counter(); P.gb(r); t.append(time.perf_counter() - t0)
    res["gb_call_us"] = dict(mean=float(np.mean(t) * 1e6), median=float(np.median(t) * 1e6), p95=float(np.percentile(t, 95) * 1e6))
    print(f"gb gate call (features + 400 trees, via ctypes): mean {res['gb_call_us']['mean']:.1f} us", flush=True)
    return res


def stream(P, raw, y, args):
    out = []
    lists = {}
    for p in args.prevalence:
        rng = np.random.default_rng(int(p * 1000) + 7)
        F, C = np.where(y)[0], np.where(~y)[0]; nf = int(round(p * args.n))
        idx = np.concatenate([rng.choice(F, nf, replace=True), rng.choice(C, args.n - nf, replace=True)]); rng.shuffle(idx)
        lists[p] = idx
    for rep in range(args.reps):
        order = POLICIES[rep % 4:] + POLICIES[:rep % 4]
        for p in args.prevalence:
            idx = lists[p]
            for pol in order:
                for i in idx[:5]:
                    P.run(pol, raw[i])                      # warm-up
                st0 = pi_state(); idle = idle_w() if args.ina219 else None
                s = None
                if args.ina219:
                    s = Sampler(); s.start(); time.sleep(0.3)
                lat, cnt = [], [0, 0, 0]
                t0 = time.perf_counter()
                for i in idx:
                    a = time.perf_counter(); _, k_ = P.run(pol, raw[i]); lat.append(time.perf_counter() - a); cnt[k_] += 1
                rel = cnt[1] + cnt[2]
                t1 = time.perf_counter()
                gross = n_s = None
                if s:
                    time.sleep(0.3); s.stop(); gross, n_s = integrate(s, t0, t1)
                lat = np.array(lat) * 1000.0; dur = t1 - t0
                row = dict(rep=rep, prevalence=p, policy=pol, n=len(idx), mean_ms=float(lat.mean()),
                           median_ms=float(np.median(lat)), p95_ms=float(np.percentile(lat, 95)), released_share=rel / len(idx),
                           path_counts=cnt,
                           duration_s=dur, idle_W=idle, power_samples=n_s,
                           gross_mJ_per_window=(gross * 1000 / len(idx)) if gross is not None else None,
                           net_mJ_per_window=((gross - idle * dur) * 1000 / len(idx)) if gross is not None and idle else None,
                           state_before=st0, state_after=pi_state())
                out.append(row)
                print(f"rep {rep} p {p:.2f} {pol:9s} {row['mean_ms']:6.1f} ms/window  released {row['released_share']:.3f}"
                      + (f"  net {row['net_mJ_per_window']:6.1f} mJ/window  gross {row['gross_mJ_per_window']:6.1f}"
                         if row["net_mJ_per_window"] is not None else "") + f"  {row['state_after'].get('temp')}", flush=True)
                time.sleep(args.settle)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--ina219", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--settle", type=float, default=20.0)
    ap.add_argument("--prevalence", default="0.45,0.10,0.01")
    a = ap.parse_args(); a.prevalence = [float(v) for v in a.prevalence.split(",")]
    cfg = json.load(open(os.path.join(PACK, "gate_config.json")))
    cfg.update(json.load(open(os.path.join(HERE, "round3_config.json"))))
    z = np.load(os.path.join(HERE, "raw_test.npz"))
    ids, raw, y = list(z["ids"]), np.ascontiguousarray(z["raw"]), z["faulty"].astype(bool)
    P = Policies(cfg)
    import onnxruntime, cv2
    R = dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), onnxruntime=onnxruntime.__version__, opencv=cv2.__version__,
             thresholds=cfg["thresholds"], pi=pi_state())
    if a.check:
        R["check"] = check(P, raw, y, ids)
    if a.stream:
        R["stream"] = stream(P, raw, y, a)
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, "pi_round3_results.json")
    allr = json.load(open(path)) if os.path.exists(path) else []
    allr.append(R); json.dump(allr, open(path, "w"), indent=1)
    print("appended to", path, "-> send this file to Claude")


if __name__ == "__main__":
    main()
