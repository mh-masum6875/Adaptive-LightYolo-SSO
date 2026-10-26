"""Paper 3 on the Raspberry Pi 4: per-stage cost and per-window cost of the gated detector.

Same protocol as Paper 2 (measure_pi.py): ONNX Runtime, CPU provider, image read with
PIL and resized to the model input, 5 warm-up runs, NMS not timed, energy from an
INA219 as E = (P_active - P_idle) x t.

Copy to the Pi, next to measure_pi.py in ~/wp4, together with the p3_pi folder
from p3_export_onnx.py (and mobilenetv3s_gate.onnx for the cascade baseline). Then:
  source ~/wp4env/bin/activate
  python p3_pi_measure.py --pack p3_pi --mode stages                 # latency, no INA219 needed
  python p3_pi_measure.py --pack p3_pi --mode stages --ina219        # + energy
  python p3_pi_measure.py --pack p3_pi --mode stream --ina219 --prevalence 0.45,0.10,0.01
Every run appends to p3_pi/pi_results.json and prints a table.
"""
from __future__ import annotations
import argparse, csv, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.expanduser("~/wp4"))


def load_img(path, size, channels=3):
    from PIL import Image
    im = Image.open(path).convert("RGB" if channels == 3 else "L").resize((size, size))
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = a.transpose(2, 0, 1) if channels == 3 else a[None]
    return np.ascontiguousarray(a[None])


SPIN = "0"


def sess(path, spin=None):
    """ONNX Runtime CPU session. Intra-op thread spinning is OFF by default here: when two sessions (stage A and
    stage B) alternate in one process, the idle session's spinning threads compete with the running one for the
    four cores and roughly double the time per window. 'spin="1"' gives ONNX Runtime's default, used by Paper 2."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.add_session_config_entry("session.intra_op.allow_spinning", SPIN if spin is None else spin)
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def ram_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Power:
    """Same INA219 helper and protocol as Paper 2 (measure_pi.py): idle power P0 is the median over ~4 s taken
    immediately before every timed run, active power the median during it."""
    def __init__(self):
        from measure_pi import PowerSampler, idle_power_w
        self.PS, self.idle_fn = PowerSampler, idle_power_w
        self.idle = None; self.idles = []
    def start(self):
        self.idle = self.idle_fn(); self.idles.append(self.idle)
        print(f"  idle {self.idle:.3f} W", flush=True)
        self.s = self.PS(); self.s.start()
    def stop(self):
        self.s.stop(); self.s.join(timeout=1); return self.s.avg_w()


def time_runs(fn, iters):
    for _ in range(5):
        fn()
    lat = []
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); lat.append((time.perf_counter() - t0) * 1000.0)
    return np.array(lat)


def stages(a, cfg, pw):
    size = cfg["img"]
    ids = [r["id"] for r in csv.DictReader(open(os.path.join(a.pack, "pi_windows", "labels.csv")))]
    x = load_img(os.path.join(a.pack, "pi_windows", ids[0] + ".png"), size)
    sf, sa, sb = (sess(os.path.join(a.pack, f)) for f in ("full.onnx", "stageA_gate.onnx", "stageB.onnx"))
    oa = sa.run(None, {"images": x})
    feeds = dict(zip(cfg["stageB_inputs"], oa[1:]))
    full = sf.run(None, {"images": x})[0]; ob = sb.run(None, feeds)[0]
    print(f"check: stage A + B vs full max abs diff {np.abs(full - ob).max():.2e}")
    sfd = sess(os.path.join(a.pack, "full.onnx"), spin="1")
    jobs = [("full", lambda: sf.run(None, {"images": x})),
            ("full_default_spinning", lambda: sfd.run(None, {"images": x})),
            ("stageA_gate", lambda: sa.run(None, {"images": x})),
            ("stageB", lambda: sb.run(None, feeds))]
    if a.ref and os.path.exists(a.ref):    # the companion paper's own WSN-YOLO export, as a cross-check
        sr = sess(a.ref, spin="1"); rname = sr.get_inputs()[0].name   # exactly as in Paper 2
        jobs.insert(1, ("reference_" + os.path.basename(a.ref), lambda: sr.run(None, {rname: x})))
    casc = os.path.join(a.pack, "mobilenetv3s_gate.onnx")
    if os.path.exists(casc):
        sc = sess(casc); xc = load_img(os.path.join(a.pack, "pi_windows", ids[0] + ".png"), 256, channels=1)
        jobs.append(("mobilenetv3s_gate", lambda: sc.run(None, {"image": xc})))
    rows = {}
    if a.only:
        jobs = [j for j in jobs if j[0] == a.only or j[0].startswith(a.only)]
        if not jobs:
            raise SystemExit(f"--only {a.only}: no such graph")
    for name, fn in jobs:
        if pw:
            pw.start()
        lat = time_runs(fn, a.iters)
        e = None
        if pw:
            p = pw.stop(); e = max(0.0, p - pw.idle) * lat.mean() if p is not None else None   # W x ms = mJ
        rows[name] = dict(mean_ms=float(lat.mean()), med_ms=float(np.median(lat)), p95_ms=float(np.percentile(lat, 95)),
                          energy_mJ=e, idle_W=pw.idle if pw else None, active_W=p if pw else None)
        print(f"{name:20s} mean {lat.mean():7.1f} ms  p95 {np.percentile(lat, 95):7.1f} ms"
              + (f"  E {e:7.1f} mJ" if e is not None else ""), flush=True)
        time.sleep(a.settle)
    for f in ("full.onnx", "stageA_gate.onnx", "stageB.onnx"):
        rows.setdefault("size_MB", {})[f] = os.path.getsize(os.path.join(a.pack, f)) / 1e6
    rows["ram_MB_process"] = ram_mb()
    return rows


def stream(a, cfg, pw):
    size, thr = cfg["img"], float(cfg["threshold"])
    lab = list(csv.DictReader(open(os.path.join(a.pack, "pi_windows", "labels.csv"))))
    faulty = [r["id"] for r in lab if r["faulty"] == "1"]; clean = [r["id"] for r in lab if r["faulty"] == "0"]
    sf, sa, sb = (sess(os.path.join(a.pack, f)) for f in ("full.onnx", "stageA_gate.onnx", "stageB.onnx"))
    out = {}
    for p in [float(v) for v in a.prevalence.split(",")]:
        rng = np.random.default_rng(int(p * 1000) + 7)
        nf = int(round(p * a.n))
        ids = list(rng.choice(faulty, nf, replace=True)) + list(rng.choice(clean, a.n - nf, replace=True))
        rng.shuffle(ids)
        # keep the 640 px windows as uint8 (about 1.2 MB each) and convert one at a time, outside the timer,
        # so 400 windows fit in the Pi's memory; float32 copies of all of them would need about 2 GB
        cache = {}
        for i in set(ids):
            from PIL import Image
            cache[i] = np.asarray(Image.open(os.path.join(a.pack, "pi_windows", i + ".png")).convert("RGB")
                                  .resize((size, size)), dtype=np.uint8)
        def to_x(i):
            return np.ascontiguousarray((cache[i].astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
        res = {}
        for mode in ("full", "gated"):
            for i in ids[:5]:
                sf.run(None, {"images": to_x(i)})
            if pw:
                pw.start()
            lat, released = [], 0
            isf = {r["id"]: r["faulty"] == "1" for r in lab}
            t_all = time.perf_counter()
            for i in ids:
                x = to_x(i)
                t0 = time.perf_counter()
                if mode == "full":
                    sf.run(None, {"images": x})
                else:
                    oa = sa.run(None, {"images": x})
                    if float(oa[0][0]) < thr:
                        released += 1
                    else:
                        sb.run(None, dict(zip(cfg["stageB_inputs"], oa[1:])))
                lat.append((time.perf_counter() - t0) * 1000.0)
            wall = time.perf_counter() - t_all
            e = None
            if pw:
                pw_w = pw.stop(); e = max(0.0, pw_w - pw.idle) * float(np.mean(lat)) if pw_w is not None else None   # W x ms = mJ
            lat = np.array(lat); fm = np.array([isf[i] for i in ids])
            res[mode] = dict(mean_ms=float(lat.mean()), p95_ms=float(np.percentile(lat, 95)), energy_mJ_per_window=e,
                             mean_ms_clean=float(lat[~fm].mean()) if (~fm).any() else None,
                             mean_ms_faulty=float(lat[fm].mean()) if fm.any() else None,
                             idle_W=pw.idle if pw else None,
                             released_share=released / len(ids) if mode == "gated" else 0.0,
                             windows_per_s=len(ids) / wall)
            print(f"prevalence {p:.2f} {mode:6s} mean {lat.mean():7.1f} ms  p95 {np.percentile(lat, 95):7.1f} ms  "
                  f"released {res[mode]['released_share']:.3f}" + (f"  E {e:7.1f} mJ/window" if e is not None else ""), flush=True)
            time.sleep(a.settle)
        res["latency_saving"] = 1 - res["gated"]["mean_ms"] / res["full"]["mean_ms"]
        if res["full"]["energy_mJ_per_window"] and res["gated"]["energy_mJ_per_window"] is not None:
            res["energy_saving"] = 1 - res["gated"]["energy_mJ_per_window"] / res["full"]["energy_mJ_per_window"]
        out[str(p)] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="p3_pi")
    ap.add_argument("--mode", choices=("stages", "stream"), required=True)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--n", type=int, default=400, help="windows per prevalence stream")
    ap.add_argument("--prevalence", default="0.45,0.10,0.01")
    ap.add_argument("--settle", type=float, default=20.0, help="seconds to rest between runs")
    ap.add_argument("--ina219", action="store_true")
    ap.add_argument("--only", default="", help="stages mode: time just this graph (one process per graph, as in Paper 2)")
    ap.add_argument("--ref", default="models/ssowinner.onnx", help="Paper 2 WSN-YOLO export, timed alongside as a cross-check")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.pack, "gate_config.json")))
    pw = Power() if a.ina219 else None
    state = {}
    try:
        import subprocess
        state["temp"] = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
        state["throttled"] = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    r = stages(a, cfg, pw) if a.mode == "stages" else stream(a, cfg, pw)
    path = os.path.join(a.pack, "pi_results.json")
    allr = json.load(open(path)) if os.path.exists(path) else {}
    allr[f"{a.mode}{'_energy' if pw else ''}{'_only_' + a.only if a.only else ''}_{time.strftime('%Y%m%d_%H%M%S')}"] = dict(result=r, pi=state, idle_W=pw.idles if pw else None)
    json.dump(allr, open(path, "w"), indent=1)
    print("appended to", path, "-> send this file to Claude")


if __name__ == "__main__":
    main()
