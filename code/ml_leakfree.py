import os
import warnings
import glob
import ast
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import t, wilcoxon
from sklearn.base import clone, BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.impute import SimpleImputer

# ============================================================
# CONFIG
# ============================================================
OUTPUT_DIR = "ml_results_v3_leakfree"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RAW_DATA_DIR = "."
AREA_KM2 = 0.16
RANDOM_STATE = 42
HIGH_TRAIN_FRACTION = 0.25

TARGETS_ALL = ["throughput_D2D", "delay_D2D", "pdr"]

LOW_MED_DENSITIES = [8, 16, 32, 52]
HIGH_DENSITIES = [64, 72, 82, 115, 156]

TRAIN_DENSITIES_B = LOW_MED_DENSITIES.copy()
TEST_DENSITIES_B = HIGH_DENSITIES.copy()

TRAIN_DENSITIES_C_LOW = LOW_MED_DENSITIES.copy()
TRAIN_DENSITIES_C_HIGH = HIGH_DENSITIES.copy()

DELAY_RAW_UNIT = "seconds"
REPORT_DELAY_IN_MS = True
CLIP_THROUGHPUT_TO_ZERO = True

RF_PARAMS = dict(
    n_estimators=300,
    max_depth=15,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

GB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=RANDOM_STATE
)

RIDGE_ALPHA = 1.0
ELASTIC_ALPHA = 1.0
ELASTIC_L1_RATIO = 0.5


# ============================================================
# DATA CLASSES
# ============================================================
@dataclass
class SplitResult:
    strategy: str
    kpi: str
    model: str
    r2: float
    rmse: float
    mae: float
    mape: float
    metric_unit: str
    test_densities: List[int]
    train_densities: List[int]


@dataclass
class CVResult:
    kpi: str
    model: str
    r2_mean: float
    r2_std: float
    rmse_mean: float
    rmse_std: float
    mape_mean: float
    ci_low: float
    ci_high: float
    metric_unit: str


# ============================================================
# HELPERS
# ============================================================
def print_header(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def safe_name(text):
    return (
        text.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
    )


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def smape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom != 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask])) * 100.0


def maybe_clip_predictions(target, y_pred):
    y_pred = np.asarray(y_pred).copy()
    if target == "throughput_D2D" and CLIP_THROUGHPUT_TO_ZERO:
        y_pred = np.maximum(y_pred, 0.0)
    if target == "pdr":
        y_pred = np.clip(y_pred, 0.0, 1.0)
    return y_pred


def scale_target_for_reporting(target, values):
    values = np.asarray(values)
    if target == "delay_D2D" and REPORT_DELAY_IN_MS and DELAY_RAW_UNIT == "seconds":
        return values * 1000.0
    return values


def metric_unit_suffix(target):
    if target == "delay_D2D" and REPORT_DELAY_IN_MS and DELAY_RAW_UNIT == "seconds":
        return "ms"
    if target == "throughput_D2D":
        return "kbps"
    return ""


def metrics_dict(target, y_true, y_pred):
    y_true_rep = scale_target_for_reporting(target, y_true)
    y_pred_rep = scale_target_for_reporting(target, y_pred)

    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": rmse(y_true_rep, y_pred_rep),
        "MAE": float(mean_absolute_error(y_true_rep, y_pred_rep)),
        "MAPE": float(mean_absolute_percentage_error(y_true_rep, y_pred_rep)),
        "sMAPE": smape(y_true_rep, y_pred_rep)
    }


def score_flag(r2):
    if r2 > 0.7:
        return "GOOD"
    if r2 > 0.3:
        return "MODERATE"
    return "POOR"


# ============================================================
# PARSE OMNeT++ VECTOR VALUES
# ============================================================
def parse_vec(s):
    if pd.isna(s):
        return []
    try:
        result = ast.literal_eval(s)
        if isinstance(result, list):
            return [float(x) for x in result]
        return [float(result)]
    except:
        try:
            return [float(x) for x in str(s).split()]
        except:
            return []


def vec_stats(values):
    arr = np.array(values)
    if len(arr) == 0:
        return {
            "mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan,
            "median": np.nan, "p25": np.nan, "p75": np.nan, "count": 0
        }
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "count": len(arr)
    }


# ============================================================
# LOAD AND PROCESS RAW OMNeT++ FILES
# ============================================================
def load_raw_data(data_dir: str = ".") -> pd.DataFrame:
    pattern = os.path.join(data_dir, "density_*_raw.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No density_*_raw.csv files found in {data_dir}")

    print(f"Found {len(files)} raw files:")
    all_car_rows = []

    for fpath in files:
        fname = os.path.basename(fpath)
        try:
            density = int(fname.split("_")[1])
        except (IndexError, ValueError):
            print(f"  WARNING: Could not parse density from {fname}, skipping")
            continue

        df_raw = pd.read_csv(fpath)
        df_raw.columns = [c.strip() for c in df_raw.columns]

        vectors = df_raw[df_raw['type'] == 'vector'].copy()
        vectors['vec_list'] = vectors['vecvalue'].apply(parse_vec)

        vectors['car_idx'] = vectors['module'].str.extract(r'car\[(\d+)\]').astype(float)
        vectors = vectors.dropna(subset=['car_idx'])
        vectors['car_idx'] = vectors['car_idx'].astype(int)

        for car_idx, car_group in vectors.groupby('car_idx'):
            row = {"density": density, "car_idx": car_idx}

            # FIX: Use rlcDelayD2D (has variance) instead of rlcPduDelayD2D (was constant)
            # Also use rlcThroughputD2D instead of rlcPduThroughputD2D
            vec_map = {
                "rlcThroughputD2D:vector": "throughput_D2D",
                "rlcDelayD2D:vector": "delay_D2D",
                "rlcPduPacketLossD2D:vector": "packet_loss_D2D",
                "measuredSinrDl:vector": "sinr_dl",
                "measuredSinrUl:vector": "sinr_ul",
                "macDelayUl:vector": "mac_delay_ul",
                "alertDelay:vector": "alert_delay",
                "averageCqiUl:vector": "cqi_ul",
                "queueLength:vector": "queue_length",
                "queueingTime:vector": "queueing_time",
                "distance:vector": "distance",
                "harqErrorRateUl:vector": "harq_error_rate",
                "harqTxAttemptsUl:vector": "harq_tx_attempts",
            }

            for vec_name, feature_prefix in vec_map.items():
                vec_data = car_group[car_group['name'] == vec_name]
                if len(vec_data) > 0:
                    values = vec_data.iloc[0]['vec_list']
                    stats = vec_stats(values)
                    for stat_name, stat_val in stats.items():
                        row[f"{feature_prefix}_{stat_name}"] = stat_val
                else:
                    for stat_name in ["mean", "std", "min", "max", "median", "p25", "p75", "count"]:
                        row[f"{feature_prefix}_{stat_name}"] = np.nan

            if "packet_loss_D2D_mean" in row and not pd.isna(row["packet_loss_D2D_mean"]):
                row["pdr"] = 1.0 - row["packet_loss_D2D_mean"]
            else:
                row["pdr"] = np.nan

            all_car_rows.append(row)

        print(f"  {fname}: density={density}, cars={vectors['car_idx'].nunique()}, total_vectors={len(vectors)}")

    df = pd.DataFrame(all_car_rows)
    print(f"\nCombined dataset: {len(df)} rows")
    print(f"Densities: {sorted(df['density'].unique().tolist())}")

    df = df.dropna(subset=["density", "throughput_D2D_mean", "delay_D2D_mean", "pdr"]).copy()
    print(f"After dropping missing targets: {len(df)} rows")

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================
def add_features(data):
    d = data.copy()
    dens = d["density"]

    d["vehicle_density_km2"] = dens / AREA_KM2
    d["log_density"] = np.log1p(dens)
    d["inv_density"] = 1.0 / (dens + 1.0)
    d["density_sq"] = dens ** 2
    d["sqrt_density"] = np.sqrt(dens)

    if "sinr_dl_mean" in d.columns:
        d["density_x_sinr_dl"] = dens * d["sinr_dl_mean"]
    if "sinr_ul_mean" in d.columns:
        d["density_x_sinr_ul"] = dens * d["sinr_ul_mean"]
    if "alert_delay_mean" in d.columns:
        d["density_x_alert"] = dens * d["alert_delay_mean"]
    if "mac_delay_ul_mean" in d.columns:
        d["density_x_mac"] = dens * d["mac_delay_ul_mean"]
    if "cqi_ul_mean" in d.columns:
        d["density_x_cqi"] = dens * d["cqi_ul_mean"]
    if "harq_error_rate_mean" in d.columns:
        d["density_x_harq_error"] = dens * d["harq_error_rate_mean"]
    if "harq_tx_attempts_mean" in d.columns:
        d["density_x_harq_tx"] = dens * d["harq_tx_attempts_mean"]

    # Polynomial density features for better non-linear extrapolation
    d["density_cubed"] = dens ** 3
    d["density_fourth"] = dens ** 4
    d["inv_sqrt_density"] = 1.0 / np.sqrt(dens + 1.0)
    d["log_density_sq"] = np.log1p(dens) ** 2

    # LEAKAGE FIX: removed delay_D2D_std based features.
    # density_x_delay_std and delay_std_over_mean were built from the delay
    # signal's own statistics (delay_std_over_mean even contains the delay
    # mean target in its denominator), inflating delay R2. They are dropped.

    # Ratio features that may generalize better
    if "sinr_dl_mean" in d.columns and "sinr_ul_mean" in d.columns:
        d["sinr_dl_over_ul"] = d["sinr_dl_mean"] / (d["sinr_ul_mean"] + 1e-9)
    if "queue_length_mean" in d.columns:
        d["density_x_queue_len"] = dens * d["queue_length_mean"]
    if "queueing_time_mean" in d.columns:
        d["density_x_queue_time"] = dens * d["queueing_time_mean"]

    return d


def build_feature_list(df):
    # Base exclusions: density bookkeeping + every statistic of the three
    # target signals (throughput, delay, packet_loss) + the pdr target.
    exclude = ["density", "car_idx",
               "throughput_D2D_mean", "throughput_D2D_std",
               "throughput_D2D_min", "throughput_D2D_max", "throughput_D2D_median",
               "throughput_D2D_p25", "throughput_D2D_p75", "throughput_D2D_count",
               "delay_D2D_mean", "delay_D2D_min", "delay_D2D_max",
               "delay_D2D_median", "delay_D2D_p25", "delay_D2D_p75", "delay_D2D_count",
               "pdr", "packet_loss_D2D_mean", "packet_loss_D2D_std",
               "packet_loss_D2D_min", "packet_loss_D2D_max", "packet_loss_D2D_median",
               "packet_loss_D2D_p25", "packet_loss_D2D_p75", "packet_loss_D2D_count"]

    # ----- LEAKAGE FIX -----
    # (a) delay_D2D_std and its derived features are statistics of the delay
    #     target signal; including them inflates delay prediction. Remove them.
    exclude += ["delay_D2D_std", "density_x_delay_std", "delay_std_over_mean"]

    # (b) Every *_count feature is the number of received samples of a signal.
    #     For alerts in particular, alert_delay_count is essentially the
    #     numerator of PDR (received messages), so the model "reads" the
    #     answer instead of predicting it. Drop ALL reception counts.
    exclude += [c for c in df.columns if c.endswith("_count")]

    return [c for c in df.columns if c not in exclude]


# ============================================================
# PER-SPLIT PREPROCESSING
# ============================================================
class PerSplitPreprocessor:
    def __init__(self):
        self.train_median = None
        self.feature_cols = None
        self._is_fitted = False

    def fit(self, train_df: pd.DataFrame, feature_cols: List[str]):
        self.feature_cols = feature_cols
        numeric_cols = train_df[feature_cols].select_dtypes(include=[np.number]).columns
        self.train_median = train_df[numeric_cols].median()
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("PerSplitPreprocessor must be fitted before transform.")
        df = df.copy()
        for col in self.feature_cols:
            if col in df.columns and col in self.train_median.index:
                df[col] = df[col].fillna(self.train_median[col])
            elif col in df.columns:
                df[col] = df[col].fillna(0)
        return df

    def fit_transform(self, train_df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        self.fit(train_df, feature_cols)
        return self.transform(train_df)


# ============================================================
# MODEL FACTORIES
# ============================================================
def make_rf():
    return RandomForestRegressor(**RF_PARAMS)


def make_gb():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("gb", GradientBoostingRegressor(**GB_PARAMS))
    ])


def make_ridge():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("ridge", Ridge(alpha=RIDGE_ALPHA))
    ])


def make_elastic():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("elastic", ElasticNet(alpha=ELASTIC_ALPHA, l1_ratio=ELASTIC_L1_RATIO,
                               random_state=RANDOM_STATE, max_iter=5000))
    ])


MODELS = {
    "Random Forest": make_rf,
    "Gradient Boost": make_gb,
    "Ridge": make_ridge,
    "Elastic Net": make_elastic
}


# ============================================================
# UNCERTAINTY QUANTIFICATION
# ============================================================
class QuantileRegressionForest(BaseEstimator, RegressorMixin):
    def __init__(self, base_estimator=None, quantiles=[0.05, 0.5, 0.95]):
        self.base_estimator = base_estimator or RandomForestRegressor(**RF_PARAMS)
        self.quantiles = quantiles

    def fit(self, X, y):
        self.base_estimator.fit(X, y)
        return self

    def predict(self, X):
        return self.base_estimator.predict(X)

    def predict_interval(self, X, confidence=0.9):
        X = np.asarray(X)
        predictions = []
        for estimator in self.base_estimator.estimators_:
            preds = estimator.predict(X)
            predictions.append(preds)
        predictions = np.array(predictions)
        lower_q = (1 - confidence) / 2
        upper_q = 1 - lower_q
        lower = np.percentile(predictions, lower_q * 100, axis=0)
        median = np.percentile(predictions, 50, axis=0)
        upper = np.percentile(predictions, upper_q * 100, axis=0)
        return lower, median, upper


def make_qrf():
    return QuantileRegressionForest()


# ============================================================
# PLOTTING
# ============================================================
def save_scatter_plot(target, y_true, y_pred, title, out_path, y_lower=None, y_upper=None):
    y_true_plot = scale_target_for_reporting(target, y_true)
    y_pred_plot = scale_target_for_reporting(target, y_pred)

    plt.figure(figsize=(6.5, 6.0))
    if y_lower is not None and y_upper is not None:
        y_lower_plot = scale_target_for_reporting(target, y_lower)
        y_upper_plot = scale_target_for_reporting(target, y_upper)
        sort_idx = np.argsort(y_true_plot)
        plt.fill_between(y_true_plot[sort_idx], y_lower_plot[sort_idx],
                         y_upper_plot[sort_idx], alpha=0.2, color='blue', label='90% PI')

    plt.scatter(y_true_plot, y_pred_plot, alpha=0.70, edgecolor="k", linewidth=0.3, s=30)
    lim_min = min(np.min(y_true_plot), np.min(y_pred_plot))
    lim_max = max(np.max(y_true_plot), np.max(y_pred_plot))
    plt.plot([lim_min, lim_max], [lim_min, lim_max], "r--", linewidth=1.8, label="Perfect fit")

    xlab = "Actual"
    ylab = "Predicted"
    unit = metric_unit_suffix(target)
    if unit:
        xlab += f" ({unit})"
        ylab += f" ({unit})"

    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(title, fontsize=11)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_residual_plot(target, y_true, y_pred, title, out_path):
    y_true_plot = scale_target_for_reporting(target, y_true)
    y_pred_plot = scale_target_for_reporting(target, y_pred)
    residuals = y_true_plot - y_pred_plot

    plt.figure(figsize=(6.5, 4.0))
    plt.scatter(y_pred_plot, residuals, alpha=0.60, edgecolor="k", linewidth=0.3, s=30)
    plt.axhline(y=0, color='r', linestyle='--', linewidth=1.5)

    unit = metric_unit_suffix(target)
    ylab = f"Residuals ({unit})" if unit else "Residuals"
    xlab = f"Predicted ({unit})" if unit else "Predicted"

    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.title(f"{title} — Residuals", fontsize=11)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_density_error_plot(target, densities, y_true, y_pred, title, out_path):
    y_true_plot = scale_target_for_reporting(target, y_true)
    y_pred_plot = scale_target_for_reporting(target, y_pred)
    errors = np.abs(y_true_plot - y_pred_plot)

    plt.figure(figsize=(8, 5))
    unique_densities = sorted(set(densities))
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_densities)))

    for i, dens in enumerate(unique_densities):
        mask = np.array(densities) == dens
        plt.scatter(np.array(densities)[mask], errors[mask],
                   alpha=0.6, color=colors[i], label=f"{dens} veh/km²", s=40)

    mean_errors = []
    for dens in unique_densities:
        mask = np.array(densities) == dens
        mean_errors.append(np.mean(errors[mask]))

    plt.plot(unique_densities, mean_errors, 'k--', linewidth=2, marker='o',
             markersize=8, label='Mean error')

    plt.xlabel("Vehicle Density (veh/km²)")
    plt.ylabel(f"Absolute Error ({metric_unit_suffix(target)})")
    plt.title(f"{title} — Error vs Density", fontsize=11)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ============================================================
# STATISTICAL UTILITIES
# ============================================================
def bootstrap_ci(values, confidence=0.95, n_bootstrap=1000):
    values = np.asarray(values)
    n = len(values)
    if n <= 1:
        mean_val = float(np.mean(values))
        return mean_val, 0.0, mean_val, mean_val

    boot_means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(values, size=n, replace=True)
        boot_means.append(np.mean(sample))

    boot_means = np.sort(boot_means)
    alpha = 1.0 - confidence
    low_idx = int(alpha / 2 * n_bootstrap)
    high_idx = int((1 - alpha / 2) * n_bootstrap)

    return float(np.mean(values)), float(np.std(values, ddof=1)),            float(boot_means[low_idx]), float(boot_means[high_idx])


def paired_wilcoxon_test(scores_a, scores_b):
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)
    if len(scores_a) != len(scores_b) or len(scores_a) < 2:
        return None
    try:
        stat, p_value = wilcoxon(scores_a, scores_b)
        return {
            "test": "Wilcoxon signed-rank",
            "statistic": float(stat),
            "p_value": float(p_value),
            "significant_05": p_value < 0.05,
            "significant_01": p_value < 0.01
        }
    except Exception:
        return None


# ============================================================
# FEATURE IMPORTANCE & ABLATION
# ============================================================
def run_feature_importance(train_df, features, targets, preprocessor):
    print_header("FEATURE IMPORTANCE (RANDOM FOREST)")
    rows = []
    ablation_rows = []

    train_proc = preprocessor.transform(train_df)
    X_train_full = train_proc[features].values

    for target in targets:
        y_train = train_proc[target].values

        rf_full = make_rf()
        rf_full.fit(X_train_full, y_train)

        imp = pd.DataFrame({
            "Feature": features,
            "Importance": rf_full.feature_importances_,
            "KPI": target
        }).sort_values("Importance", ascending=False)

        rows.append(imp)
        top5 = list(zip(imp.head(5)["Feature"], np.round(imp.head(5)["Importance"], 4)))
        print(f"{target}: {top5}")

        if len(features) > 1:
            top_feature = imp.iloc[0]["Feature"]
            reduced_features = [f for f in features if f != top_feature]
            X_train_reduced = train_proc[reduced_features].values

            rf_reduced = make_rf()
            rf_reduced.fit(X_train_reduced, y_train)

            kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            r2_full = []
            r2_reduced = []

            for train_idx, val_idx in kf.split(X_train_full):
                rf_f = make_rf()
                rf_f.fit(X_train_full[train_idx], y_train[train_idx])
                r2_full.append(r2_score(y_train[val_idx], rf_f.predict(X_train_full[val_idx])))

                rf_r = make_rf()
                rf_r.fit(X_train_reduced[train_idx], y_train[train_idx])
                r2_reduced.append(r2_score(y_train[val_idx], rf_r.predict(X_train_reduced[val_idx])))

            ablation_rows.append({
                "KPI": target,
                "Removed_Feature": top_feature,
                "R2_full_mean": np.mean(r2_full),
                "R2_reduced_mean": np.mean(r2_reduced),
                "R2_drop": np.mean(r2_full) - np.mean(r2_reduced)
            })

            print(f"  Ablation (removed {top_feature}): R² drop = {np.mean(r2_full) - np.mean(r2_reduced):.4f}")

    fi_df = pd.concat(rows, ignore_index=True)
    fi_df.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"), index=False)

    if ablation_rows:
        ablation_df = pd.DataFrame(ablation_rows)
        ablation_df.to_csv(os.path.join(OUTPUT_DIR, "ablation_study.csv"), index=False)

    return fi_df


# ============================================================
# MAIN EVALUATION
# ============================================================
def evaluate_split(strategy_name, train_df, test_df, features, targets,
                   include_uncertainty=False):
    rows = []
    per_density_results = []

    preprocessor = PerSplitPreprocessor()
    train_proc = preprocessor.fit_transform(train_df, features)
    test_proc = preprocessor.transform(test_df)

    train_densities = sorted(train_proc['density'].unique().tolist())
    test_densities = sorted(test_proc['density'].unique().tolist())

    for target in targets:
        y_train = train_proc[target].values
        y_test = test_proc[target].values
        X_train = train_proc[features].values
        X_test = test_proc[features].values
        test_densities_arr = test_proc['density'].values

        print(f"\n[{strategy_name}] {target}")
        print(f"Train range: [{y_train.min():.6f}, {y_train.max():.6f}]")
        print(f"Test  range: [{y_test.min():.6f}, {y_test.max():.6f}]")

        for model_name, model_factory in MODELS.items():
            model = clone(model_factory())
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred = maybe_clip_predictions(target, y_pred)

            m = metrics_dict(target, y_test, y_pred)

            result = SplitResult(
                strategy=strategy_name,
                kpi=target,
                model=model_name,
                r2=m["R2"],
                rmse=m["RMSE"],
                mae=m["MAE"],
                mape=m["MAPE"],
                metric_unit=metric_unit_suffix(target),
                test_densities=test_densities,
                train_densities=train_densities
            )
            rows.append(result)

            print(
                f"  {model_name:16s} "
                f"R2={m['R2']:.4f}  "
                f"RMSE={m['RMSE']:.6f} {metric_unit_suffix(target)}  "
                f"MAE={m['MAE']:.6f} {metric_unit_suffix(target)}  "
                f"MAPE={m['MAPE']:.4f}%  "
                f"sMAPE={m['sMAPE']:.4f}%  "
                f"[{score_flag(m['R2'])}]"
            )

            for dens in sorted(set(test_densities_arr)):
                mask = test_densities_arr == dens
                if np.sum(mask) > 0:
                    dens_r2 = r2_score(y_test[mask], y_pred[mask])
                    dens_rmse = rmse(
                        scale_target_for_reporting(target, y_test[mask]),
                        scale_target_for_reporting(target, y_pred[mask])
                    )
                    per_density_results.append({
                        "Strategy": strategy_name,
                        "KPI": target,
                        "Model": model_name,
                        "Density": dens,
                        "R2": dens_r2,
                        "RMSE": dens_rmse,
                        "N_samples": int(np.sum(mask))
                    })

            if include_uncertainty and model_name == "Random Forest":
                qrf = make_qrf()
                qrf.fit(X_train, y_train)
                y_lower, y_median, y_upper = qrf.predict_interval(X_test, confidence=0.9)
                y_lower = maybe_clip_predictions(target, y_lower)
                y_upper = maybe_clip_predictions(target, y_upper)
                coverage = np.mean((y_test >= y_lower) & (y_test <= y_upper))
                print(f"    QRF 90% PI coverage: {coverage:.3f}")
                plot_name = f"{safe_name(strategy_name)}_{safe_name(target)}_{safe_name(model_name)}_with_pi.png"
                plot_title = f"{strategy_name} - {target} - {model_name} (with 90% PI)"
            else:
                y_lower = y_upper = None
                plot_name = f"{safe_name(strategy_name)}_{safe_name(target)}_{safe_name(model_name)}.png"
                plot_title = f"{strategy_name} - {target} - {model_name}"

            save_scatter_plot(target, y_test, y_pred, plot_title,
                            os.path.join(OUTPUT_DIR, plot_name), y_lower, y_upper)

            res_plot_name = f"{safe_name(strategy_name)}_{safe_name(target)}_{safe_name(model_name)}_residuals.png"
            save_residual_plot(target, y_test, y_pred, plot_title,
                             os.path.join(OUTPUT_DIR, res_plot_name))

            dens_plot_name = f"{safe_name(strategy_name)}_{safe_name(target)}_{safe_name(model_name)}_density_error.png"
            save_density_error_plot(target, test_densities_arr, y_test, y_pred,
                                  plot_title, os.path.join(OUTPUT_DIR, dens_plot_name))

    return rows, pd.DataFrame(per_density_results)


def run_cross_validation(df, features, targets):
    print_header("5-FOLD CROSS-VALIDATION (BOOTSTRAP CI)")
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for target in targets:
        y_all = df[target].values
        print(f"\nCV Target: {target}")

        for model_name, model_factory in MODELS.items():
            fold_r2 = []
            fold_rmse = []
            fold_mape = []

            for train_idx, test_idx in kf.split(df):
                train_fold = df.iloc[train_idx].copy()
                test_fold = df.iloc[test_idx].copy()

                preproc = PerSplitPreprocessor()
                train_proc = preproc.fit_transform(train_fold, features)
                test_proc = preproc.transform(test_fold)

                X_train = train_proc[features].values
                y_train = train_proc[target].values
                X_test = test_proc[features].values
                y_test = test_proc[target].values

                model = clone(model_factory())
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_pred = maybe_clip_predictions(target, y_pred)

                fold_r2.append(r2_score(y_test, y_pred))

                y_test_rep = scale_target_for_reporting(target, y_test)
                y_pred_rep = scale_target_for_reporting(target, y_pred)
                fold_rmse.append(rmse(y_test_rep, y_pred_rep))
                fold_mape.append(mean_absolute_percentage_error(y_test_rep, y_pred_rep))

            r2_mean, r2_std, ci_low, ci_high = bootstrap_ci(fold_r2, confidence=0.95)
            rmse_mean = float(np.mean(fold_rmse))
            rmse_std = float(np.std(fold_rmse, ddof=1))
            mape_mean = float(np.mean(fold_mape))

            result = CVResult(
                kpi=target,
                model=model_name,
                r2_mean=r2_mean,
                r2_std=r2_std,
                rmse_mean=rmse_mean,
                rmse_std=rmse_std,
                mape_mean=mape_mean,
                ci_low=ci_low,
                ci_high=ci_high,
                metric_unit=metric_unit_suffix(target)
            )
            rows.append(result)

            print(
                f"  {model_name:16s} "
                f"R2={r2_mean:.4f} ± {r2_std:.4f}  "
                f"95% CI=[{ci_low:.4f}, {ci_high:.4f}]  "
                f"RMSE={rmse_mean:.6f} ± {rmse_std:.6f} {metric_unit_suffix(target)}  "
                f"MAPE={mape_mean:.4f}%"
            )

    cv_df = pd.DataFrame([{
        "KPI": r.kpi,
        "Model": r.model,
        "R2_mean": r.r2_mean,
        "R2_std": r.r2_std,
        "RMSE_mean": r.rmse_mean,
        "RMSE_std": r.rmse_std,
        "MAPE_mean": r.mape_mean,
        "CI_low": r.ci_low,
        "CI_high": r.ci_high,
        "CI_type": "95% Bootstrap CI for mean",
        "MetricUnit": r.metric_unit
    } for r in rows])

    cv_df.to_csv(os.path.join(OUTPUT_DIR, "kfold_results.csv"), index=False)
    return cv_df


# ============================================================
# LEARNING CURVES
# ============================================================
def run_learning_curves(df, features, targets):
    print_header("LEARNING CURVES: HIGH-DENSITY SAMPLE EFFICIENCY")

    low_med = df[df["density"].isin(TRAIN_DENSITIES_C_LOW)].copy()
    high_all = df[df["density"].isin(TRAIN_DENSITIES_C_HIGH)].copy()

    fractions = [0.1, 0.25, 0.5, 0.75, 0.90]
    rows = []

    for target in targets:
        print(f"\nTarget: {target}")

        for frac in fractions:
            high_train_parts = []
            high_test_parts = []

            for dens in TRAIN_DENSITIES_C_HIGH:
                sub = high_all[high_all["density"] == dens].copy()
                if len(sub) < 2:
                    continue

                sub_train, sub_test = train_test_split(
                    sub, train_size=frac, random_state=RANDOM_STATE
                )

                high_train_parts.append(sub_train)
                high_test_parts.append(sub_test)

            if not high_train_parts or not high_test_parts:
                continue

            high_train = pd.concat(high_train_parts, ignore_index=True)
            high_test = pd.concat(high_test_parts, ignore_index=True) if high_test_parts else pd.DataFrame(columns=df.columns)

            if len(high_test) == 0:
                continue

            train_lc = pd.concat([low_med, high_train], ignore_index=True)

            split_preproc = PerSplitPreprocessor()
            train_proc = split_preproc.fit_transform(train_lc, features)
            test_proc = split_preproc.transform(high_test)

            X_train = train_proc[features].values
            y_train = train_proc[target].values
            X_test = test_proc[features].values
            y_test = test_proc[target].values

            for model_name, model_factory in MODELS.items():
                model = clone(model_factory())
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_pred = maybe_clip_predictions(target, y_pred)

                r2 = r2_score(y_test, y_pred)
                rmse_val = rmse(
                    scale_target_for_reporting(target, y_test),
                    scale_target_for_reporting(target, y_pred)
                )

                rows.append({
                    "Target": target,
                    "Model": model_name,
                    "HighDensityFraction": frac,
                    "R2": r2,
                    "RMSE": rmse_val,
                    "TrainSize": len(train_lc),
                    "TestSize": len(high_test)
                })

                print(f"  {model_name:16s} frac={frac:.2f}  R2={r2:.4f}  RMSE={rmse_val:.6f}")

    lc_df = pd.DataFrame(rows)
    lc_df.to_csv(os.path.join(OUTPUT_DIR, "learning_curves.csv"), index=False)

    for target in targets:
        plt.figure(figsize=(10, 6))
        target_df = lc_df[lc_df["Target"] == target]

        for model_name in MODELS.keys():
            model_df = target_df[target_df["Model"] == model_name]
            if len(model_df) > 0:
                plt.plot(model_df["HighDensityFraction"], model_df["R2"],
                        marker='o', label=model_name, linewidth=2)

        plt.xlabel("Fraction of High-Density Data in Training")
        plt.ylabel("R² Score")
        plt.title(f"Learning Curve: {target} — R² vs High-Density Training Fraction")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.ylim(-0.5, 1.05)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"learning_curve_{safe_name(target)}.png"), dpi=300)
        plt.close()

    return lc_df


# ============================================================
# STATISTICAL COMPARISON
# ============================================================
def compare_strategies_statistically(summary_df):
    print_header("STATISTICAL COMPARISON: STRATEGY B vs C")

    results = []

    for target in summary_df["KPI"].unique():
        for model in summary_df["Model"].unique():
            b_data = summary_df[
                (summary_df["KPI"] == target) &
                (summary_df["Model"] == model) &
                (summary_df["Strategy"] == "B_LowToHigh")
            ]
            c_data = summary_df[
                (summary_df["KPI"] == target) &
                (summary_df["Model"] == model) &
                (summary_df["Strategy"] == "C_PartialHigh")
            ]

            if len(b_data) > 0 and len(c_data) > 0:
                merged = pd.merge(
                    b_data[["Density", "R2"]],
                    c_data[["Density", "R2"]],
                    on="Density", suffixes=("_B", "_C")
                )

                if len(merged) >= 3:
                    test_result = paired_wilcoxon_test(
                        merged["R2_B"].values,
                        merged["R2_C"].values
                    )

                    if test_result:
                        results.append({
                            "KPI": target,
                            "Model": model,
                            **test_result
                        })

                        sig_marker = "***" if test_result["significant_01"] else "**" if test_result["significant_05"] else "ns"
                        print(f"  {model:16s} {target}: p={test_result['p_value']:.4f} {sig_marker}")

    if results:
        stats_df = pd.DataFrame(results)
        stats_df.to_csv(os.path.join(OUTPUT_DIR, "statistical_tests.csv"), index=False)

    return results


# ============================================================
# COMPARISON CHARTS
# ============================================================
def plot_comparison_chart(summary_df, filename, title, strategies=None):
    plot_df = summary_df.copy()
    if strategies is not None:
        plot_df = plot_df[plot_df["Strategy"].isin(strategies)].copy()

    pivot = plot_df.pivot_table(index=["KPI", "Model"], columns="Strategy", values="R2")
    ax = pivot.plot(kind="bar", figsize=(12, 6), width=0.82)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("R2")
    ax.set_xlabel("")
    plt.xticks(rotation=45, ha="right")
    plt.ylim(min(-0.6, pivot.min().min() - 0.1), 1.05)
    plt.grid(axis="y", alpha=0.25)
    plt.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


def plot_extrapolation_degradation(per_density_df, filename, title):
    if per_density_df.empty:
        return

    plt.figure(figsize=(10, 6))

    for (strategy, model), group in per_density_df.groupby(["Strategy", "Model"]):
        if strategy in ["B_LowToHigh", "C_PartialHigh"]:
            group = group.sort_values("Density")
            plt.plot(group["Density"], group["R2"],
                    marker='o', label=f"{strategy} — {model}", linewidth=2)

    plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    plt.xlabel("Vehicle Density (veh/km²)")
    plt.ylabel("R² Score")
    plt.title(title, fontsize=12, fontweight="bold")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.grid(alpha=0.25)
    plt.ylim(-1.0, 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print_header("V2X ML PIPELINE — RAW OMNeT++ FILES")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Delay raw unit: {DELAY_RAW_UNIT}")
    print(f"Report delay in ms: {REPORT_DELAY_IN_MS}")
    print("FIX: Uses rlcDelayD2D:vector (has variance [0.005, 0.056] s)")
    print("     Instead of rlcPduDelayD2D:vector (was constant)")
    print("FIX: Removed packet_loss_D2D features from model inputs (data leakage for PDR)")
    print("     Removed sinr_x_loss interaction feature")
    print("FIX: Added delay_D2D_std as feature to help delay generalization")
    print("     Added density_x_cqi, density_x_harq_error, density_x_harq_tx features")
    print("     Added polynomial density features (cubed, fourth, inv_sqrt)")
    print("     Added density_x_delay_std, delay_std_over_mean interactions")
    print("     Added queue_length/time density interactions for extrapolation")

    df = load_raw_data(RAW_DATA_DIR)
    df["vehicle_density_km2"] = df["density"] / AREA_KM2

    targets = ["throughput_D2D_mean", "delay_D2D_mean", "pdr"]

    missing = [t for t in targets if t not in df.columns]
    if missing:
        raise ValueError(f"Missing targets: {missing}")

    df = add_features(df)
    features = build_feature_list(df)

    print_header("DATA SUMMARY")
    print(f"Samples: {len(df)}")
    print(f"Densities: {sorted(df['density'].unique().tolist())}")
    print(f"Targets: {targets}")
    print(f"Features ({len(features)}): {features[:5]}...")

    if "delay_D2D_mean" in df.columns:
        dmin = df["delay_D2D_mean"].min()
        dmax = df["delay_D2D_mean"].max()
        dmean = df["delay_D2D_mean"].mean()
        print(f"\nDelay D2D: [{dmin:.6f}, {dmax:.6f}] s, mean={dmean:.6f} s ({scale_target_for_reporting('delay_D2D', [dmean])[0]:.2f} ms)")

    if "throughput_D2D_mean" in df.columns:
        tmin = df["throughput_D2D_mean"].min()
        tmax = df["throughput_D2D_mean"].max()
        tmean = df["throughput_D2D_mean"].mean()
        print(f"Throughput D2D: [{tmin:.2f}, {tmax:.2f}] kbps, mean={tmean:.2f} kbps")

    # Strategy A
    print_header("STRATEGY A — RANDOM 80/20 SPLIT")
    df_train_A, df_test_A = train_test_split(
        df, test_size=0.20, stratify=df["density"].astype(str), random_state=RANDOM_STATE
    )
    summary_A, per_dens_A = evaluate_split(
        "A_Random", df_train_A, df_test_A, features, targets, include_uncertainty=True
    )

    # Strategy B
    print_header("STRATEGY B — LOW/MED TRAIN, HIGH TEST")
    train_B = df[df["density"].isin(TRAIN_DENSITIES_B)].copy()
    test_B = df[df["density"].isin(TEST_DENSITIES_B)].copy()
    print(f"Train: {len(train_B)}, Test: {len(test_B)}")
    summary_B, per_dens_B = evaluate_split("B_LowToHigh", train_B, test_B, features, targets)

    # Strategy C
    print_header("STRATEGY C — LOW/MED + 25% HIGH TRAIN")
    low_med = df[df["density"].isin(TRAIN_DENSITIES_C_LOW)].copy()
    high_all = df[df["density"].isin(TRAIN_DENSITIES_C_HIGH)].copy()

    high_train_parts, high_test_parts = [], []
    for dens in TRAIN_DENSITIES_C_HIGH:
        sub = high_all[high_all["density"] == dens].copy()
        if len(sub) < 2:
            high_train_parts.append(sub)
            continue
        sub_train, sub_test = train_test_split(sub, train_size=HIGH_TRAIN_FRACTION, random_state=RANDOM_STATE)
        high_train_parts.append(sub_train)
        high_test_parts.append(sub_test)

    high_train = pd.concat(high_train_parts, ignore_index=True) if high_train_parts else pd.DataFrame(columns=df.columns)
    high_test = pd.concat(high_test_parts, ignore_index=True) if high_test_parts else pd.DataFrame(columns=df.columns)
    train_C = pd.concat([low_med, high_train], ignore_index=True)
    test_C = high_test.copy()
    print(f"Train: {len(train_C)}, Test: {len(test_C)}")
    summary_C, per_dens_C = evaluate_split("C_PartialHigh", train_C, test_C, features, targets)

    # Save
    all_results = summary_A + summary_B + summary_C
    summary_df = pd.DataFrame([{
        "Strategy": r.strategy, "KPI": r.kpi, "Model": r.model,
        "R2": r.r2, "RMSE": r.rmse, "MAE": r.mae, "MAPE": r.mape,
        "MetricUnit": r.metric_unit,
        "TrainDensities": str(r.train_densities), "TestDensities": str(r.test_densities)
    } for r in all_results])
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "results_summary_all_strategies.csv"), index=False)

    per_density_all = pd.concat([per_dens_A, per_dens_B, per_dens_C], ignore_index=True)
    per_density_all.to_csv(os.path.join(OUTPUT_DIR, "per_density_results.csv"), index=False)

    cv_df = run_cross_validation(df, features, targets)

    preproc_fi = PerSplitPreprocessor()
    preproc_fi.fit(df_train_A, features)
    fi_df = run_feature_importance(df_train_A, features, targets, preproc_fi)

    lc_df = run_learning_curves(df, features, targets)
    stats_results = compare_strategies_statistically(per_density_all)

    print_header("COMPARISON CHARTS")
    plot_comparison_chart(summary_df, "comparison_all_strategies_r2.png", "R2: A vs B vs C")
    plot_comparison_chart(summary_df, "comparison_B_vs_C_r2.png", "R2: B vs C", strategies=["B_LowToHigh", "C_PartialHigh"])
    plot_extrapolation_degradation(per_density_all, "extrapolation_degradation.png", "R² Degradation vs Density")

    config_df = pd.DataFrame([
        {"Key": "RAW_DATA_DIR", "Value": RAW_DATA_DIR},
        {"Key": "AREA_KM2", "Value": AREA_KM2},
        {"Key": "PREPROCESSING", "Value": "Per-split + SimpleImputer"},
        {"Key": "DATA_SOURCE", "Value": "OMNeT++ raw vector files"},
        {"Key": "DELAY_VECTOR", "Value": "rlcDelayD2D:vector (variance [0.005, 0.056] s)"},
    ])
    config_df.to_csv(os.path.join(OUTPUT_DIR, "run_config.csv"), index=False)

    print_header("DONE")
    print("All results saved to:", OUTPUT_DIR)
