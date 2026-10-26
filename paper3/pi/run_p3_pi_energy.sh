#!/bin/bash
# Paper 3, per-graph energy exactly as Paper 2 session 2: each graph in its OWN process, idle power measured
# just before it, 30 s rest between graphs. Three repeats so the table can give mean and spread.
#   bash run_p3_pi_energy.sh        (about 15 minutes)
set -e
cd ~/wp4
source ~/wp4env/bin/activate
LOG=~/wp4/p3_pi_energy_$(date +%Y%m%d_%H%M).txt
{
echo "=== sensor check (look for 40) ==="; i2cdetect -y 1
vcgencmd measure_temp; vcgencmd get_throttled
for rep in 1 2 3; do
  for g in full reference_ssowinner full_default_spinning stageA_gate stageB mobilenetv3s_gate; do
    echo ""; echo "### repeat $rep  $g"
    python p3_pi_measure.py --pack p3_pi --mode stages --ina219 --only "$g" --settle 0
    sleep 30
  done
done
echo ""; vcgencmd measure_temp; vcgencmd get_throttled
} 2>&1 | tee "$LOG"
echo "DONE. Send Claude: ~/wp4/p3_pi/pi_results.json and $LOG"
