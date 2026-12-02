# Paper 3, Raspberry Pi round 3 (about 45 minutes, most of it unattended)

What it measures: the whole path from the 4 x 64 raw readings to fault boxes (render, OpenCV resize, gates, detector
parts, NMS) for four policies (full detector, band gate, gradient-boosting gate, two-stage), first the release
decisions on all 1,470 test windows, then paired streams at 45%, 10% and 1% faulty windows, three repeats with the
policy order rotated, energy integrated from the INA219 over each timed loop.

1. Power the Pi through the INA219, as in October (address 0x40). Keep the case and fan exactly as before.
2. Copy this whole folder (pi_round3, including p3_pi with the three .onnx files) to the Pi as ~/wp4/pi_round3
   (USB stick or: scp -r pi_round3 pi@<pi-address>:~/wp4/).
3. On the Pi: let it idle for a minute, then
       cd ~/wp4/pi_round3
       bash run_round3.sh
   Do not use the Pi while it runs.
4. When it prints DONE, copy the folder ~/wp4/pi_round3/round3 back to this folder and tell Claude.
