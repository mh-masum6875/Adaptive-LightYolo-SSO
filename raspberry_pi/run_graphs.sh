#!/bin/bash
# Latency and energy of the gated WSN-YOLO on the Raspberry Pi 4.
#   Session 1 (latency):  the INA219 stays in the cable but is not read, so the logger does not load the CPU.
#   Session 2 (energy):   the same runs with the INA219 sampled (--ina219).
# Run from ~/early_exit with the Pi powered through the INA219:   bash run_graphs.sh
# Everything is saved to ~/early_exit/pi_pack/pi_results.json and a log ~/early_exit/pi_pack_<date>.txt
set -e
cd ~/early_exit
source ~/early_exit/venv/bin/activate
[ -d pi_pack ] || tar xzf pi_pack.tgz
LOG=~/early_exit/pi_pack_$(date +%Y%m%d_%H%M).txt
{
echo "=== sensor check (look for 40) ==="; i2cdetect -y 1
echo "=== Pi state ==="; vcgencmd measure_temp; vcgencmd get_throttled
echo ""; echo "######## SESSION 1: latency (no power logging)"
python measure_graphs.py --pack pi_pack --mode stages
sleep 30
python measure_graphs.py --pack pi_pack --mode stream --prevalence 0.45,0.10,0.01
sleep 60
echo ""; echo "######## SESSION 2: energy (INA219)"
python measure_graphs.py --pack pi_pack --mode stages --ina219
sleep 30
python measure_graphs.py --pack pi_pack --mode stream --prevalence 0.45,0.10,0.01 --ina219
echo ""; echo "=== Pi state after ==="; vcgencmd measure_temp; vcgencmd get_throttled
} 2>&1 | tee "$LOG"
echo ""
echo "DONE: ~/early_exit/pi_pack/pi_results.json and $LOG"
