# Safety-calibrated control barriers for adaptive systems

**Version 2.0.0 · H. Hamam · MIT**

This release reproduces the calibrated power-mean study and simulated planar robot benchmark. Download and extract RINENG_Replication_v2.zip for the complete snapshot, including the CSV files. The notebook and study.py are independent entry points. The earlier UVIF notebook is retained on GitHub for historical context. Its settings and results are separate from this study.

## Run

Use a writable directory and Python 3.12. Install NumPy and Matplotlib with `python -m pip install -r requirements.txt`. Run `python study.py` or open Calibrated_Barriers_v2.ipynb in Jupyter and run all cells with IPython. No external data are needed. The run overwrites matching files in results/. The checked environment used NumPy 2.5.4 and Matplotlib 3.11.2. Floating point ties can vary by platform.

## Reading the outputs

* volume.csv counts draws admitted inside each required box. A first floor of 0.15 denotes the linear ramp up to 0.65. erosion.csv records the last value of a depleted channel at a common threshold and after recalibration.
* missions.csv contains 14,700 simulated controller runs with common scenario IDs (0–299), final position in metres, step of completion (121 means censored), rejected polls, squared-speed integral, a mission-level floor breach flag, and minimum true scores of executed segments. summary.csv aggregates each setting. Time is capped at 24 s. trace.csv records scenario 0 in the baseline.
* paired.csv uses paired percentile intervals over scenarios. Positive differences count p greater than q. Figures geometry, route and noise are saved as PDF and PNG.
* Orders 2, 1, 0, -1 and -4 are calibrated separately. Box tests each floor. Free bypasses the gate. Loose and tight scale floors, gust doubles the known lateral velocity disturbance, biased adds uniform signed clearance noise, guarded subtracts its bound, fixed disables adaptation, fine increases the action grid from 35 to 117.
* Seeds 281226, 167 and 405 control geometry/erosion, missions and bootstrap. The notebook checks intercepts, nesting, threshold equivalence and simulated floor compliance under exact or guarded evaluation. The model assumes preview of within-step drift and an ideal brake. It is a synthetic benchmark, unsuitable for deployment as robot control software.

## Reference results

With the default exact measurements, 0, 0, 2, 98, 300 and 300 of 300 missions finish in the order shown above (excluding free). With noisy clearance the order -4 filter breaches a floor in 144 missions. With the guard it completes all 300 without a breach. Distinct scenarios, settings and controller evaluations must not be pooled as independent replications.
