# Raspberry Pi 4 measurement (Table VII and Fig. 5 of the paper)

Hardware: Raspberry Pi 4 Model B (4 GB, 64-bit OS), INA219 current/power monitor on I2C address 0x40 in series with the 5 V supply, as in the WSN-YOLO study.
Software: Python 3 virtual environment with `onnxruntime`, `numpy`, `Pillow` and (for power) `pi-ina219`.

1. Build the ONNX pack on a GPU/CPU machine with `code/p3_export_onnx.py` (see `../RUN_DICC.md`, step 4). It contains `stageA_gate.onnx` (layers 0 to L plus the gate), `stageB.onnx` (layers L+1 to the end), `full.onnx`, `gate_config.json`, and the 1,470 test windows.
2. Copy the pack, `p3_pi_measure.py` and `run_p3_pi.sh` to `~/wp4` on the Pi.
3. On the Pi, let it idle for a minute, then run `bash run_p3_pi.sh`. Session 1 times every graph without power logging; session 2 measures net energy E = (P_a - P_0) t with each graph in its own process, three repeats.
4. The results are written to `p3_pi/pi_results.json` and a dated log.

ONNX Runtime intra-op thread spinning is disabled for every Paper 3 graph (`session.intra_op.allow_spinning = 0`); the script also times the full detector with default spinning for comparison.
