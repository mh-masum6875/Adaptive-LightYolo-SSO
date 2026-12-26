#!/bin/bash
# Whole path from raw readings to fault boxes on the Raspberry Pi 4 (about 40 minutes). Run from the copied folder:
#   cd ~/early_exit/raspberry_pi && bash run_full_path.sh
set -e
cd "$(dirname "$0")"
source ~/early_exit/venv/bin/activate
python -c "import cv2" 2>/dev/null || pip install opencv-python-headless
python -c "import ina219" 2>/dev/null || pip install pi-ina219
mkdir -p output
LOG=output/full_path_$(date +%Y%m%d_%H%M).txt
{
echo "=== sensor check (look for 40) ==="; i2cdetect -y 1 || true
echo "=== Pi state ==="; vcgencmd measure_temp; vcgencmd get_throttled; vcgencmd measure_clock arm
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
echo "=== build the C gate and check it against scikit-learn ==="
gcc -O2 -o gb_gate gb_gate.c -lm && ./gb_gate
gcc -O2 -shared -fPIC -DGB_LIB -o libgb.so gb_gate.c -lm
echo "=== decisions of every policy on the 1,470 test windows (no power logging) ==="
python full_path.py --check
sleep 60
echo "=== paired streams with energy: 4 policies x 3 prevalences x 3 repeats ==="
python full_path.py --stream --ina219
echo "=== Pi state after ==="; vcgencmd measure_temp; vcgencmd get_throttled
} 2>&1 | tee "$LOG"
echo "DONE: results in output/"
