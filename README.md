# Human Activity Recognition (UCI HAR) – Time-Series ML Pipeline

A simple, beginner-friendly Jupyter Notebook (`Time_Series_Sensor_Data_Analytics.ipynb`) for Human Activity Recognition using the **raw inertial sensor signals** from the UCI HAR Dataset.

## Assignment Requirements Covered

1. **Acquire time-series sensor data:** Loads the official UCI HAR Dataset (`data/UCI HAR Dataset/`) — 50 Hz triaxial accelerometer and gyroscope signals across 30 volunteers and 6 activities (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`), segmented into 2.56-second windows (128 samples/window).
2. **Prepare & clean data:** Verifies tensor shapes (`(7352, 128, 9)` train, `(2947, 128, 9)` test), checks for `NaN`/`Inf` values (with linear interpolation fallback), confirms zero subject overlap between train (21 subjects) and test (9 subjects), and normalizes features using `StandardScaler` fit on the training set only.
3. **Extract time-series features:** Computes 6 statistical features (**mean, std, min, max, RMS, range**) across the 9 raw inertial channels and 3 Euclidean vector magnitudes, producing **72 features** per window.
4. **Train ML classifier:** Trains a `RandomForestClassifier` (`n_estimators=100`, `random_state=42`) on the training split and evaluates on the held-out test split.
5. **Evaluate performance:**
   - **Test Accuracy:** `83.44%`
   - **Macro Precision:** `83.68%` | **Macro Recall:** `82.96%` | **Macro F1-Score:** `83.21%`
   - **Weighted F1-Score:** `83.54%`
6. **Embedded deployment analysis:** Reports decision tree complexity (`62,520` nodes, max depth `30`, `~732.66 KB` estimated C flash), single-window latency, and an accuracy-vs-size trade-off sweep showing a compact 20-tree depth-10 forest reaches `84.05%` accuracy in `~83.74 KB` flash.

## Project Structure

```text
SW/
├── data/
│   └── UCI HAR Dataset/      # Official sensor dataset (train & test splits)
├── figures/                  # 6 generated PNG charts
├── models/
│   └── har_pipeline.joblib   # Trained StandardScaler + RandomForest pipeline
├── outputs/
│   ├── metrics.json          # Overall metrics, complexity & trade-off summary
│   ├── per_class_metrics.csv # Precision, recall & F1 per activity
│   ├── confusion_matrix.csv  # 6x6 confusion matrix
│   └── embedded_tradeoffs.csv# Compact Random Forest size vs accuracy results
├── Time_Series_Sensor_Data_Analytics.ipynb  # Single beginner-friendly notebook for all steps
├── requirements.txt          # Python dependencies
└── README.md
```

## How to Run

1. Install dependencies:

```powershell
pip install -r requirements.txt
```

2. Open and run all cells in `Time_Series_Sensor_Data_Analytics.ipynb` (Jupyter / VS Code).

All outputs, the saved model, and all 6 figures in `figures/` will be generated automatically.



##dataset link:
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
