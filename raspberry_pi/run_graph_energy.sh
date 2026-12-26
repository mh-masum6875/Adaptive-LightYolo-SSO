#!/bin/bash
# Per-graph energy: each graph in its OWN process, idle power measured
# just before it, 30 s rest between graphs. Three repeats give the mean and spread.
#   bash run_graph_energy.sh        (about 15 minutes)
set -e
cd ~/early_exit
source ~/early_exit/venv/bin/activate
LOG=~/early_exit/pi_pack_energy_$(date +%Y%m%d_%H%M).txt
{
echo "=== sensor check (look for 40) ==="; i2cdetect -y 1
vcgencmd measure_temp; vcgencmd get_throttled
for rep in 1 2 3; do
  for g in full reference_ssowinner full_default_spinning stageA_gate stageB mobilenetv3s_gate; do
    echo ""; echo "### repeat $rep  $g"
    python measure_graphs.py --pack pi_pack --mode stages --ina219 --only "$g" --settle 0
    sleep 30
  done
done
echo ""; vcgencmd measure_temp; vcgencmd get_throttled
} 2>&1 | tee "$LOG"
echo "DONE: ~/early_exit/pi_pack/pi_results.json and $LOG"
