"""
WSN Assignment - Paper 27
"Machine learning approach for anomaly detection in wireless sensor data" (2011)
Course: Wireless Sensor Networks (P22EC7023), PES College of Engineering, Mandya

Single script, runs end to end:  python wsn_anomaly.py
 1. Generates synthetic WSN temperature/humidity time series (Intel-Lab style)
    with labelled injected anomalies (spike, stuck-at, drift, noise burst).
 2. Builds sliding-window features.
 3. Implements the paper's method (Haar DWT features + SVM) and compares it with a
    3-sigma baseline, Isolation Forest, SVM on raw features and Random Forest
    over N_RUNS independent runs.
 4. Reports precision / recall / F1 as mean +- std, saves figures and CSV tables.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix

MASTER_SEED = 42          # fixed seed -> reproducible results
N_RUNS = 10               # independent runs (>= 10 as required)
N_NODES = 5               # sensor nodes per run
N_SAMPLES = 2880          # 10 days x 288 samples (one every 5 min)
ANOM_FRACTION = 0.05      # approx. fraction of anomalous samples
WIN = 9                   # sliding window length
OUT = "results"
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- data ----
def generate_node(rng):
    """One node: diurnal temperature, anti-correlated humidity, labelled anomalies."""
    t = np.arange(N_SAMPLES)
    day = 2 * np.pi * t / 288
    base_T = 24 + rng.uniform(-2, 2) + 4 * np.sin(day - np.pi / 2)
    # slow random-walk weather component
    base_T += np.cumsum(rng.normal(0, 0.01, N_SAMPLES))
    temp = base_T + rng.normal(0, 0.15, N_SAMPLES)
    hum = 55 - 1.8 * (temp - 24) + rng.normal(0, 0.6, N_SAMPLES)
    label = np.zeros(N_SAMPLES, dtype=int)
    ftype = np.zeros(N_SAMPLES, dtype=int)   # 0 normal, 1 spike, 2 stuck, 3 drift, 4 noise

    n_events = int(ANOM_FRACTION * N_SAMPLES / 4)
    for _ in range(n_events):
        kind = rng.choice(["spike", "stuck", "drift", "noise"])
        s = rng.integers(20, N_SAMPLES - 40)
        if kind == "spike":                    # single-sample outlier
            temp[s] += rng.choice([-1, 1]) * rng.uniform(5, 12)
            label[s] = 1; ftype[s] = 1
        elif kind == "stuck":                  # sensor frozen at a value
            L = rng.integers(6, 12)
            temp[s:s + L] = temp[s]
            hum[s:s + L] = hum[s]
            label[s:s + L] = 1; ftype[s:s + L] = 2
        elif kind == "drift":                  # ramp fault
            L = rng.integers(8, 15)
            temp[s:s + L] += np.linspace(0, rng.uniform(4, 8), L)
            label[s:s + L] = 1; ftype[s:s + L] = 3
        else:                                  # noise burst
            L = rng.integers(5, 10)
            temp[s:s + L] += rng.normal(0, 2.5, L)
            hum[s:s + L] += rng.normal(0, 6, L)
            label[s:s + L] = 1; ftype[s:s + L] = 4
    return temp, hum, label, ftype


def features(temp, hum):
    """Sliding-window features that capture level, change and local behaviour."""
    T, H = pd.Series(temp), pd.Series(hum)
    f = pd.DataFrame()
    f["T"] = T
    f["H"] = H
    f["dT"] = T.diff().fillna(0)
    f["dH"] = H.diff().fillna(0)
    f["T_dev_med"] = T - T.rolling(WIN, center=True, min_periods=1).median()
    f["H_dev_med"] = H - H.rolling(WIN, center=True, min_periods=1).median()
    f["T_std"] = T.rolling(WIN, center=True, min_periods=2).std().fillna(0)
    f["H_std"] = H.rolling(WIN, center=True, min_periods=2).std().fillna(0)
    # spatio-physical consistency: humidity should follow temperature
    f["TH_resid"] = H - (55 - 1.8 * (T - 24))
    # frozen-sensor indicator: number of identical consecutive readings
    f["T_range"] = (T.rolling(WIN, center=True, min_periods=1).max()
                    - T.rolling(WIN, center=True, min_periods=1).min())
    return f.values



# ------------------------------------------------------- Haar DWT features --
DWT_WIN, DWT_LEVELS = 16, 3


def haar_dwt(w, levels):
    """Multi-level Haar DWT of a 1-D window. Returns (approx, [detail_1..detail_L])."""
    a, details = np.asarray(w, float), []
    for _ in range(levels):
        d = (a[0::2] - a[1::2]) / np.sqrt(2)      # detail (high-pass) coefficients
        a = (a[0::2] + a[1::2]) / np.sqrt(2)      # approximation (low-pass)
        details.append(d)
    return a, details


def dwt_features(temp, hum):
    """Paper-style features: wavelet detail energies of a sliding window (T and H)."""
    n, h = len(temp), DWT_WIN // 2
    out = np.zeros((n, 12))   # 6 features per signal (T, H)
    Tp, Hp = np.pad(temp, h, mode="edge"), np.pad(hum, h, mode="edge")
    for i in range(n):
        row = []
        for sig in (Tp, Hp):
            w = sig[i:i + DWT_WIN]
            a, det = haar_dwt(w - np.median(w), DWT_LEVELS)     # remove local level
            row += [np.log1p(np.sum(d ** 2)) for d in det]      # detail energy, levels 1-3
            row += [a[0], a[1]]                                 # signed approximation coeffs
            row += [np.log1p(np.max(np.abs(det[0])))]           # peak level-1 detail
        out[i] = row
    return out


def build_run(seed):
    rng = np.random.default_rng(seed)
    X, W, y, node, FT = [], [], [], [], []
    for n in range(N_NODES):
        temp, hum, lab, ft = generate_node(rng)
        FT.append(ft)
        X.append(features(temp, hum)); W.append(dwt_features(temp, hum))
        y.append(lab); node.append(np.full(N_SAMPLES, n))
    return np.vstack(X), np.vstack(W), np.concatenate(y), np.concatenate(node), np.concatenate(FT)


# ------------------------------------------------------------ detectors ----
def baseline_zscore(Xtr, Xte, k=3.0):
    """Baseline: classic 3-sigma rule on temperature residual from local median."""
    r_tr = Xtr[:, 4]
    mu, sd = r_tr.mean(), r_tr.std() + 1e-9
    return (np.abs((Xte[:, 4] - mu) / sd) > k).astype(int)


def iso_forest(Xtr, Xte, seed):
    sc = StandardScaler().fit(Xtr)
    m = IsolationForest(n_estimators=200, contamination=ANOM_FRACTION,
                        random_state=seed).fit(sc.transform(Xtr))
    return (m.predict(sc.transform(Xte)) == -1).astype(int)


def svm_clf(Xtr, ytr, Xte, seed):
    """RBF-kernel SVM classifier (supervised). Used with raw or DWT features."""
    sc = StandardScaler().fit(Xtr)
    m = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced",
            random_state=seed).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


def rand_forest(Xtr, ytr, Xte, seed):
    sc = StandardScaler().fit(Xtr)
    m = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                               random_state=seed, n_jobs=-1).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte))


# ----------------------------------------------------------------- main ----
def main():
    rng_master = np.random.default_rng(MASTER_SEED)
    seeds = rng_master.integers(0, 10_000, N_RUNS)
    methods = ["3-sigma baseline", "Isolation Forest", "SVM (raw)", "Random Forest", "DWT+SVM (paper)"]
    rows, trows, cm_total = [], [], {m: np.zeros((2, 2), int) for m in methods}
    demo = None

    for run, seed in enumerate(seeds):
        X, W, y, node, FT = build_run(int(seed))
        test = node >= 3               # nodes 3,4 -> test ; nodes 0-2 -> train
        Xtr, ytr, Xte, yte = X[~test], y[~test], X[test], y[test]
        Wtr, Wte = W[~test], W[test]
        preds = {
            methods[0]: baseline_zscore(Xtr, Xte),
            methods[1]: iso_forest(Xtr, Xte, int(seed)),
            methods[2]: svm_clf(Xtr, ytr, Xte, int(seed)),
            methods[3]: rand_forest(Xtr, ytr, Xte, int(seed)),
            methods[4]: svm_clf(Wtr, ytr, Wte, int(seed)),     # paper's method
        }
        for m, p in preds.items():
            rows.append(dict(run=run + 1, seed=int(seed), method=m,
                             accuracy=accuracy_score(yte, p),
                             precision=precision_score(yte, p, zero_division=0),
                             recall=recall_score(yte, p, zero_division=0),
                             f1=f1_score(yte, p, zero_division=0)))
            cm_total[m] += confusion_matrix(yte, p, labels=[0, 1])
            for k, name in enumerate(["spike", "stuck", "drift", "noise"], start=1):
                trows.append(dict(run=run + 1, method=m, fault=name, recall=p[FT[test] == k].mean()))
        if run == 0:
            demo = (Xte[:N_SAMPLES], yte[:N_SAMPLES], {m: p[:N_SAMPLES] for m, p in preds.items()})
        print(f"run {run + 1}/{N_RUNS} done")

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/all_runs.csv", index=False)
    tdf = pd.DataFrame(trows)
    tsum = tdf.groupby(["method", "fault"])["recall"].agg(["mean", "std"]).reset_index()
    tsum.to_csv(f"{OUT}/recall_by_fault_type.csv", index=False)
    summ = df.groupby("method")[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"]).loc[methods]
    summ.to_csv(f"{OUT}/summary_mean_std.csv")
    print("\n=== Mean +- std over", N_RUNS, "runs ===")
    for m in methods:
        s = summ.loc[m]
        print(f"{m:18s} P={s[('precision','mean')]:.3f}+-{s[('precision','std')]:.3f}  "
              f"R={s[('recall','mean')]:.3f}+-{s[('recall','std')]:.3f}  "
              f"F1={s[('f1','mean')]:.3f}+-{s[('f1','std')]:.3f}  "
              f"Acc={s[('accuracy','mean')]:.4f}+-{s[('accuracy','std')]:.4f}")

    # Fig 1: time series with true + detected anomalies (run 1, node 3)
    Xd, yd, pd_ = demo
    seg = slice(0, 700)
    fig, ax = plt.subplots(3, 1, figsize=(7, 5.6), sharex=True)
    for a, m in zip(ax, ["3-sigma baseline", "Isolation Forest", "DWT+SVM (paper)"]):
        a.plot(Xd[seg, 0], lw=0.8, color="tab:blue")
        tr = np.where(yd[seg] == 1)[0]
        dt = np.where(pd_[m][seg] == 1)[0]
        a.scatter(tr, Xd[seg, 0][tr], s=16, facecolors="none", edgecolors="red", label="true anomaly")
        a.scatter(dt, Xd[seg, 0][dt], s=6, color="green", label="detected")
        a.set_ylabel("Temp (°C)"); a.set_title(m, fontsize=9)
    ax[0].legend(fontsize=7, loc="upper right"); ax[-1].set_xlabel("Sample index")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig1_timeseries.png", dpi=200); plt.close()

    # Fig 2: bar chart precision / recall / F1 with std error bars
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.25
    for i, met in enumerate(["precision", "recall", "f1"]):
        ax.bar(np.arange(5) + (i - 1) * w, [summ.loc[m][(met, "mean")] for m in methods],
               w, yerr=[summ.loc[m][(met, "std")] for m in methods], capsize=3, label=met)
    ax.set_xticks(range(5)); ax.set_xticklabels([m.replace(" ", "\n", 1) for m in methods], fontsize=7)
    ax.set_ylim(0, 1.2); ax.legend(fontsize=8, ncol=3, loc="upper right"); ax.set_ylabel("Score")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig2_metrics.png", dpi=200); plt.close()

    # Fig 3: aggregated confusion matrices
    fig, axs = plt.subplots(2, 3, figsize=(6, 3.8))
    axs = axs.ravel(); axs[5].axis("off")
    for a, m in zip(axs, methods):
        a.imshow(cm_total[m], cmap="Blues")
        for (i, j), v in np.ndenumerate(cm_total[m]):
            a.text(j, i, v, ha="center", va="center", fontsize=8,
                   color="white" if v > cm_total[m].max() / 2 else "black")
        a.set_title(m, fontsize=8); a.set_xticks([0, 1]); a.set_yticks([0, 1])
        a.set_xticklabels(["Norm", "Anom"], fontsize=7); a.set_yticklabels(["Norm", "Anom"], fontsize=7)
        a.set_xlabel("Predicted", fontsize=7); a.set_ylabel("True", fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig3_confusion.png", dpi=200); plt.close()
    print("Figures and CSV saved in ./results")


if __name__ == "__main__":
    main()
