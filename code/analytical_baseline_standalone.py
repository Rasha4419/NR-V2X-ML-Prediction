"""
ANALYTICAL DENSITY-ONLY BASELINE  -  STANDALONE VERSION
=======================================================
THIS FILE NEEDS NOTHING ELSE. Do NOT edit anything.

WHAT TO DO:
  1. Put this file in the folder that has your density_*_raw.csv files
     (the same PythonProject1 folder).
  2. Run it:   python analytical_baseline_standalone.py
  3. It prints a results table and saves:
         analytical_baseline_results.csv
     Send me that CSV.

WHAT IT DOES:
  Predicts each KPI (throughput, delay, PDR) using ONLY the vehicle
  density, with a simple closed-form formula:
       y = b0 + b1*log(1+rho) + b2*sqrt(rho) + b3*rho + b4*rho^2 + b5/(1+rho)
  This is the "analytical baseline". Comparing it to your ML model shows
  how much the link/protocol features actually add.

  It uses the SAME density splits and SAME random seed (42) as your
  pipeline, so the comparison is fair.
"""

import os
import glob
import ast
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# ---- same settings as your pipeline ----
RANDOM_STATE = 42
LOW = [8, 16, 32, 52]
HIGH = [64, 72, 82, 115, 156]
HIGH_FRAC = 0.25
TARGETS = ["throughput_D2D_mean", "delay_D2D_mean", "pdr"]
OUT_CSV = "analytical_baseline_results.csv"


# ---- minimal raw-file reader (only needs density + the 3 targets) ----
def parse_vec(s):
    if pd.isna(s):
        return []
    try:
        r = ast.literal_eval(s)
        return [float(x) for x in r] if isinstance(r, list) else [float(r)]
    except Exception:
        try:
            return [float(x) for x in str(s).split()]
        except Exception:
            return []


def load_targets(data_dir="."):
    files = sorted(glob.glob(os.path.join(data_dir, "density_*_raw.csv")))
    if not files:
        raise FileNotFoundError(
            "No density_*_raw.csv files found. Put this script in the folder "
            "that contains them.")
    print(f"Found {len(files)} raw files.")
    rows = []
    # we only need these three vectors to build the targets
    want = {
        "rlcThroughputD2D:vector": "throughput_D2D",
        "rlcDelayD2D:vector": "delay_D2D",
        "rlcPduPacketLossD2D:vector": "packet_loss_D2D",
    }
    for fpath in files:
        fname = os.path.basename(fpath)
        try:
            density = int(fname.split("_")[1])
        except (IndexError, ValueError):
            print(f"  skip {fname} (cannot read density)")
            continue
        dfr = pd.read_csv(fpath)
        dfr.columns = [c.strip() for c in dfr.columns]
        vec = dfr[dfr["type"] == "vector"].copy()
        vec["vec_list"] = vec["vecvalue"].apply(parse_vec)
        vec["car_idx"] = vec["module"].str.extract(r"car\[(\d+)\]").astype(float)
        vec = vec.dropna(subset=["car_idx"])
        vec["car_idx"] = vec["car_idx"].astype(int)
        for car_idx, g in vec.groupby("car_idx"):
            row = {"density": density}
            for vname, prefix in want.items():
                d = g[g["name"] == vname]
                if len(d) > 0 and len(d.iloc[0]["vec_list"]) > 0:
                    row[f"{prefix}_mean"] = float(np.mean(d.iloc[0]["vec_list"]))
                else:
                    row[f"{prefix}_mean"] = np.nan
            # PDR = 1 - mean packet loss  (same as your pipeline)
            pl = row.get("packet_loss_D2D_mean", np.nan)
            row["pdr"] = (1.0 - pl) if not pd.isna(pl) else np.nan
            rows.append(row)
        print(f"  {fname}: density={density}, cars={vec['car_idx'].nunique()}")
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["density", "throughput_D2D_mean",
                           "delay_D2D_mean", "pdr"]).reset_index(drop=True)
    print(f"Total samples after cleaning: {len(df)}")
    return df


def design_matrix(rho):
    rho = np.asarray(rho, dtype=float)
    return np.column_stack([
        np.ones_like(rho),
        np.log1p(rho),
        np.sqrt(rho),
        rho,
        rho ** 2,
        1.0 / (1.0 + rho),
    ])


def fit_and_score(train_df, test_df, target):
    beta, *_ = np.linalg.lstsq(design_matrix(train_df["density"].values),
                               train_df[target].values, rcond=None)
    pred = design_matrix(test_df["density"].values) @ beta
    if target == "throughput_D2D_mean":
        pred = np.maximum(pred, 0.0)
    if target == "pdr":
        pred = np.clip(pred, 0.0, 1.0)
    yte = test_df[target].values
    return r2_score(yte, pred), float(np.sqrt(mean_squared_error(yte, pred)))


def main():
    print("\n" + "=" * 60)
    print("ANALYTICAL DENSITY-ONLY BASELINE (standalone)")
    print("=" * 60)
    df = load_targets(".")

    # Strategy A: stratified 80/20 (same as pipeline)
    train_A, test_A = train_test_split(
        df, test_size=0.20, stratify=df["density"].astype(str),
        random_state=RANDOM_STATE)

    # Strategy B: low/med train, high test
    train_B = df[df["density"].isin(LOW)].copy()
    test_B = df[df["density"].isin(HIGH)].copy()

    # Strategy C: B + 25% of each high density (same as pipeline)
    low_med = df[df["density"].isin(LOW)].copy()
    high_all = df[df["density"].isin(HIGH)].copy()
    htr, hte = [], []
    for dens in HIGH:
        sub = high_all[high_all["density"] == dens].copy()
        if len(sub) < 2:
            htr.append(sub)
            continue
        s_tr, s_te = train_test_split(sub, train_size=HIGH_FRAC,
                                      random_state=RANDOM_STATE)
        htr.append(s_tr)
        hte.append(s_te)
    train_C = pd.concat([low_med] + htr, ignore_index=True)
    test_C = pd.concat(hte, ignore_index=True)

    strategies = {"A_Random": (train_A, test_A),
                  "B_LowToHigh": (train_B, test_B),
                  "C_PartialHigh": (train_C, test_C)}

    rows = []
    for sname, (tr, te) in strategies.items():
        print(f"\n--- {sname} (train={len(tr)}, test={len(te)}) ---")
        for t in TARGETS:
            r2, rm = fit_and_score(tr, te, t)
            rows.append({"Strategy": sname, "KPI": t,
                         "R2": round(r2, 4), "RMSE": round(rm, 6)})
            print(f"  {t:22s} R2={r2:9.4f}   RMSE={rm:.5g}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\nSaved: {OUT_CSV}")
    print("Send me this CSV to add the baseline column to the paper.")


if __name__ == "__main__":
    main()
