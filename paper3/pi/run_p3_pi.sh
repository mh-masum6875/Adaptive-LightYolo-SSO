#!/bin/bash
# Paper 3 on the Raspberry Pi 4: the gated WSN-YOLO, same protocol as the Paper 2 round-2 sessions.
#   Session 1 (latency):  the INA219 stays in the cable but is not read, so the logger does not load the CPU.
#   Session 2 (energy):   the same runs with the INA219 sampled (--ina219).
# Run from ~/wp4 with the Pi powered through the INA219:   bash run_p3_pi.sh
# Everything is saved to ~/wp4/p3_pi/pi_results.json and a log ~/wp4/p3_pi_<date>.txt
set -e
cd ~/wp4
source ~/wp4env/bin/activate
[ -d p3_pi ] || tar xzf p3_pi.tgz
LOG=~/wp4/p3_pi_$(date +%Y%m%d_%H%M).txt
{
echo "=== sensor check (look for 40) ==="; i2cdetect -y 1
echo "=== Pi state ==="; vcgencmd measure_temp; vcgencmd get_throttled
echo ""; echo "######## SESSION 1: latency (no power logging)"
python p3_pi_measure.py --pack p3_pi --mode stages
sleep 30
python p3_pi_measure.py --pack p3_pi --mode stream --prevalence 0.45,0.10,0.01
sleep 60
echo ""; echo "######## SESSION 2: energy (INA219)"
python p3_pi_measure.py --pack p3_pi --mode stages --ina219
sleep 30
python p3_pi_measure.py --pack p3_pi --mode stream --prevalence 0.45,0.10,0.01 --ina219
echo ""; echo "=== Pi state after ==="; vcgencmd measure_temp; vcgencmd get_throttled
} 2>&1 | tee "$LOG"
echo ""
echo "DONE. Send Claude:  ~/wp4/p3_pi/pi_results.json  and  $LOG   then: sudo poweroff"
