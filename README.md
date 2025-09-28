# coffee-opt-gaussian
Optimize coffee brewing with Gaussian Process and Bayesian Optimization

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Coffee Drip Optimization — scikit-learn (GP + Bayesian Optimization)
"""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from scipy.stats import norm

DESIGN_CSV = Path("coffee_lhd_plan_stage1.csv")
RESULTS_CSV = Path("coffee_results.csv")
OUT_SUGGEST_CSV = Path("coffee_suggestions_next.csv")

FEATURES = ["brew_ratio_g_per_100g", "bloom_time_s", "water_temp_C"]
TARGET = "score_overall"
BO_BOUNDS = {"brew_ratio_g_per_100g": (5.5, 8.5), "bloom_time_s": (20.0, 60.0), "water_temp_C": (85.0, 96.0)}
N_CANDIDATES, N_TOP_SUGGEST = 5000, 6

def load_data(design_csv: Path, results_csv: Path):
    df_design = pd.read_csv(design_csv)
    df_res = pd.read_csv(results_csv)
    if "run_id" in df_design.columns and "run_id" in df_res.columns:
        df = pd.merge(df_design, df_res, on="run_id", how="inner")
    else:
        df = pd.merge(df_design, df_res, on=FEATURES, how="inner")
    if df.empty: raise ValueError("No overlap between design and results.")
    return df_design, df

def build_gp(n_feat: int) -> Pipeline:
    kernel = C(1.0, (1e-3,1e3))*Matern(length_scale=np.ones(n_feat), length_scale_bounds=(1e-2,1e3), nu=2.5) \
             + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-6,1e1))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=0.0, normalize_y=True, n_restarts_optimizer=5, random_state=42)
    return Pipeline([("scaler", StandardScaler()), ("gp", gp)])

def EI(mu, sigma, y_best, xi=0.01):
    sigma = np.maximum(sigma, 1e-12)
    imp = mu - y_best - xi
    Z = imp / sigma
    return np.maximum(imp * norm.cdf(Z) + sigma * norm.pdf(Z), 0.0)

def sample_candidates(n, bounds):
    rng = np.random.default_rng(123)
    return pd.DataFrame({k: rng.uniform(lo, hi, size=n) for k,(lo,hi) in bounds.items()})

def suggest_next(model, X, y, bounds, n_cand, n_top):
    cand = sample_candidates(n_cand, bounds)
    mu, std = model.predict(cand, return_std=True)
    ei = EI(mu, std, y.max(), xi=0.01)
    cand["pred_mean"], cand["pred_std"], cand["EI"] = mu, std, ei
    cand = cand.sort_values("EI", ascending=False).head(n_top).reset_index(drop=True)
    cand["brew_ratio_g_per_100g"] = cand["brew_ratio_g_per_100g"].round(2)
    cand["bloom_time_s"] = cand["bloom_time_s"].round(0).astype(int)
    cand["water_temp_C"] = cand["water_temp_C"].round(1)
    return cand

def main():
    df_design, df = load_data(DESIGN_CSV, RESULTS_CSV)
    df = df.dropna(subset=[TARGET])
    if df.empty: raise ValueError(f"No target '{TARGET}' found.")
    X, y = df[FEATURES].copy(), df[TARGET].to_numpy(float)
    model = build_gp(len(FEATURES))
    cv = KFold(n_splits=min(5, len(df)), shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
    print(f"[CV] R2 mean={scores.mean():.3f}  std={scores.std():.3f}  n={len(df)}")
    model.fit(X, y)
    gp = model.named_steps["gp"]
    ls = gp.kernel_.k1.k2.length_scale
    print("\n[Feature importance proxy ~ 1/length_scale]")
    for name, invls in zip({i:n for i,n in enumerate(FEATURES)}.values(), 1.0/ls):
        print(f"  {name}: {invls:.3f}")
    sug = suggest_next(model, X, y, BO_BOUNDS, N_CANDIDATES, N_TOP_SUGGEST)
    print("\n[Next experiments suggested]")
    print(sug)
    sug.to_csv(OUT_SUGGEST_CSV, index=False)
    print(f"\nSaved: {OUT_SUGGEST_CSV.resolve()}")

if __name__ == "__main__":
    main()
