# Raspberry Pi 4 measurements

Hardware: Raspberry Pi 4 Model B (4 GB, 64-bit OS) with an INA219 current and power monitor (I2C address 0x40) in series with the 5 V supply.
Software: a Python 3 environment with `onnxruntime`, `numpy`, `Pillow`, `opencv-python-headless`, and `pi-ina219`. ONNX Runtime thread spinning is disabled for every graph.

## Per graph

`src/export_onnx.py` writes the folder `pi_pack` (the graphs, `gate_config.json`, and the test windows). Copy it to `~/early_exit` on the Pi with the files of this folder and `measure_pi.py` from LightYolo-SSO, then run

```bash
bash run_graphs.sh          # latency, then net energy
bash run_graph_energy.sh    # three repeats, one process per graph
```

Net energy is E = (P_a - P_0) t, with P_a the median power during a run, P_0 the median idle power before it, and t the mean time per inference.

## Raw readings to fault boxes

Place `pi_pack` and the C gate (`raw_gate/gb_gate.c`, `gb_model.h`, `test_windows.u8`, `test_probs.f64`) next to the scripts, then run

```bash
bash run_full_path.sh           # release decisions on 1,470 windows, then paired streams at 45%, 10%, and 1% faulty windows
python full_path_heldout.py     # the raw-signal gate with thresholds from one calibration half
```

## Measured results (`results/`)

| File | Content |
|---|---|
| `graph_measurements.json` | latency and energy per graph |
| `full_path_streams.json`, `full_path_log.txt`, `full_path_latency_log.txt` | whole path, four policies |
| `heldout_streams.json`, `heldout_streams_log.txt`, `heldout_lost_detections.json` | thresholds from one calibration half |
| `desktop_cpu_check.json` | release decisions of the same code on a desktop CPU |
