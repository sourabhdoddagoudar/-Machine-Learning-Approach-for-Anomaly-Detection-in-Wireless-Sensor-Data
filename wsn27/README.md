# WSN Assignment – Paper 27
**Machine learning approach for anomaly detection in wireless sensor data (2011)**
Course: Wireless Sensor Networks (P22EC7023), PES College of Engineering, Mandya

## What this does
Single script `wsn_anomaly.py` that, end to end:
1. Generates synthetic temperature/humidity data for 5 sensor nodes (10 days, 5-min sampling) with labelled injected anomalies (spike, stuck-at, drift, noise burst).
2. Builds sliding-window features.
3. Compares a **3-sigma baseline** with **Isolation Forest**, **SVM (raw features)**, **Random Forest** and the paper's **DWT+SVM**.
4. Repeats over **10 independent runs** (fixed master seed 42) and reports precision / recall / F1 as mean ± std.

Train/test split in each run: nodes 0-2 train, nodes 3-4 test.

## Requirements
Python 3.9+, `numpy`, `pandas`, `scikit-learn`, `matplotlib`

    pip install numpy pandas scikit-learn matplotlib

## Run
    python wsn_anomaly.py

Takes about a minute. Outputs go to `results/`:
- `all_runs.csv` – metrics of every run
- `summary_mean_std.csv` – mean ± std table
- `recall_by_fault_type.csv` – recall per fault type (spike, stuck, drift, noise)
- `fig1_timeseries.png`, `fig2_metrics.png`, `fig3_confusion.png` (`fig0_block.png` is the block diagram used in the report)

## Reproducibility
`MASTER_SEED = 42` generates the 10 per-run seeds, so results repeat exactly on the same library versions.

## Note
The data is synthetic (the Intel Berkeley lab dataset was not available offline). To use real data, replace `generate_node()` with a loader that returns `temp, hum, label` arrays.
