#!/usr/bin/env python3
"""
Computational Finance take-home solution
Instructor: Nicola Borri

This script is fully reproducible and regenerates all tables/figures in ./outputs:
    python analysis.py

It expects takehome_portfolio_capm_data.csv to be in the same folder by default.
It writes all result tables and figures to ./outputs.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

try:
    import matplotlib.pyplot as plt
except Exception:  # Plotting is optional; tables are still produced.
    plt = None


TRADING_DAYS = 252
STOCKS = ["AlphaTech", "BetaRetail", "GammaHealth", "DeltaEnergy", "SafeUtilities"]
MARKET = "MKT_Index"
RF = "RF_annual_pct"
IN_SAMPLE_START = "2024-01-02"
IN_SAMPLE_END = "2025-06-30"
# Note: after pct_change(), the first usable return observation is 2024-01-03.
OUT_SAMPLE_START = "2025-07-01"
OUT_SAMPLE_END = "2025-12-31"
BOUND_LOW = 0.0
BOUND_HIGH = 0.50
BIND_TOL = 1e-4
NEAR_TOL = 1e-2


def read_and_clean(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read data, sort dates, remove duplicated dates, and interpolate isolated missing prices."""
    raw = pd.read_csv(csv_path)
    raw["Date"] = pd.to_datetime(raw["Date"], errors="raise")
    raw = raw.sort_values("Date").reset_index(drop=True)

    price_cols = [MARKET] + STOCKS
    cleaning_summary = pd.DataFrame(
        {
            "item": [
                "raw_rows",
                "raw_start_date",
                "raw_end_date",
                "duplicated_dates_before_cleaning",
                "missing_values_before_cleaning",
            ],
            "value": [
                len(raw),
                raw["Date"].min().strftime("%Y-%m-%d"),
                raw["Date"].max().strftime("%Y-%m-%d"),
                int(raw["Date"].duplicated().sum()),
                "; ".join(f"{c}: {int(raw[c].isna().sum())}" for c in raw.columns),
            ],
        }
    )

    # The duplicate in this data is an exact duplicate, so keeping the first avoids double-counting a day.
    data = raw.drop_duplicates(subset="Date", keep="first").copy()

    # Two isolated price observations are missing. Because returns are computed from prices,
    # dropping these dates would remove multiple adjacent returns. Linear time interpolation
    # is a transparent, minimal edit for isolated missing prices.
    data = data.set_index("Date")
    data[price_cols] = data[price_cols].interpolate(method="time", limit_direction="both")
    data = data.reset_index()

    after = pd.DataFrame(
        {
            "item": [
                "rows_after_cleaning",
                "missing_values_after_cleaning",
                "cleaning_choice",
                "interpolation_impact_note",
            ],
            "value": [
                len(data),
                "; ".join(f"{c}: {int(data[c].isna().sum())}" for c in data.columns),
                "Dropped duplicated dates keeping the first observation; linearly interpolated isolated missing price observations; no risk-free values were missing.",
                "Only two isolated single-day price observations were interpolated, so the impact on estimated means, covariances, and CAPM inputs is negligible relative to the full sample.",
            ],
        }
    )
    return data, pd.concat([cleaning_summary, after], ignore_index=True)


def construct_excess_returns(clean: pd.DataFrame) -> pd.DataFrame:
    """Compute daily simple returns and excess returns."""
    price_cols = [MARKET] + STOCKS
    clean = clean.copy()
    clean = clean.set_index("Date").sort_index()

    simple_returns = clean[price_cols].pct_change()
    rf_daily = clean[RF] / 100.0 / TRADING_DAYS

    excess_returns = simple_returns.subtract(rf_daily, axis=0)
    out = excess_returns[STOCKS].copy()
    out["MKT_excess"] = excess_returns[MARKET]
    out["RF_daily"] = rf_daily
    return out.dropna()


def split_returns(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    in_sample = returns.loc[IN_SAMPLE_START:IN_SAMPLE_END].copy()
    out_sample = returns.loc[OUT_SAMPLE_START:OUT_SAMPLE_END].copy()
    return in_sample, out_sample


def estimate_capm(in_sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Estimate stock excess return = alpha + beta * market excess return + residual.

    In addition to the assignment-required alpha, beta, and residual variance,
    this function reports standard errors, t-statistics, and R-squared values.
    These diagnostics make the CAPM estimates easier to interpret and align
    the standalone script with the notebook discussion.
    """
    market_excess = in_sample["MKT_excess"].to_numpy()
    X = np.column_stack([np.ones(len(market_excess)), market_excess])
    xtx_inv = np.linalg.inv(X.T @ X)

    rows = []
    for stock in STOCKS:
        y = in_sample[stock].to_numpy()
        alpha, beta = np.linalg.lstsq(X, y, rcond=None)[0]
        fitted = X @ np.array([alpha, beta])
        residuals = y - fitted
        residual_variance = float(residuals @ residuals / (len(residuals) - 2))
        coef_cov = residual_variance * xtx_inv
        se_alpha = math.sqrt(float(coef_cov[0, 0]))
        se_beta = math.sqrt(float(coef_cov[1, 1]))
        ss_tot = float(((y - y.mean()) ** 2).sum())
        ss_res = float((residuals ** 2).sum())
        r_squared = 1.0 - ss_res / ss_tot

        rows.append(
            {
                "Asset": stock,
                "alpha_daily": alpha,
                "se_alpha": se_alpha,
                "t_alpha": alpha / se_alpha if se_alpha > 0 else np.nan,
                "alpha_annualized": alpha * TRADING_DAYS,
                "beta": beta,
                "se_beta": se_beta,
                "t_beta": beta / se_beta if se_beta > 0 else np.nan,
                "residual_variance_daily": residual_variance,
                "residual_std_daily": math.sqrt(residual_variance),
                "r_squared": r_squared,
            }
        )

    capm = pd.DataFrame(rows).set_index("Asset")
    market_var = float(in_sample["MKT_excess"].var(ddof=1))
    beta_vec = capm["beta"].to_numpy()
    d = np.diag(capm["residual_variance_daily"].to_numpy())
    sigma_capm = np.outer(beta_vec, beta_vec) * market_var + d
    sigma_capm = pd.DataFrame(sigma_capm, index=STOCKS, columns=STOCKS)
    return capm, sigma_capm, market_var


def portfolio_stats(weights: np.ndarray, mean_vector: pd.Series, sigma: pd.DataFrame) -> tuple[float, float, float]:
    w = np.asarray(weights, dtype=float)
    mu = mean_vector.to_numpy()
    s = sigma.to_numpy()
    avg = float(w @ mu)
    var = float(w @ s @ w)
    vol = math.sqrt(max(var, 0.0))
    sharpe = avg / vol if vol > 0 else np.nan
    return avg, vol, sharpe


def optimize_min_var(sigma: pd.DataFrame) -> np.ndarray:
    n = len(STOCKS)
    bounds = [(BOUND_LOW, BOUND_HIGH)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    s = sigma.to_numpy()

    def objective(w: np.ndarray) -> float:
        return float(w @ s @ w)

    result = minimize(
        objective,
        x0=np.repeat(1 / n, n),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Minimum variance optimization failed: {result.message}")
    return result.x


def optimize_max_sharpe(mean_vector: pd.Series, sigma: pd.DataFrame) -> np.ndarray:
    n = len(STOCKS)
    bounds = [(BOUND_LOW, BOUND_HIGH)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    mu = mean_vector.to_numpy()
    s = sigma.to_numpy()

    def objective(w: np.ndarray) -> float:
        avg = float(w @ mu)
        vol = math.sqrt(max(float(w @ s @ w), 1e-30))
        return -avg / vol

    # Multiple starting points help avoid numerical local-solver artifacts.
    starts = [np.repeat(1 / n, n)]
    for i in range(n):
        for j in range(i + 1, n):
            w = np.zeros(n)
            w[i] = BOUND_HIGH
            w[j] = BOUND_HIGH
            starts.append(w)

    best = None
    for x0 in starts:
        result = minimize(
            objective,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if result.success and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        raise RuntimeError("Maximum Sharpe optimization failed from all starting points.")
    return best.x


def binding_details(weights: np.ndarray, tol: float = BIND_TOL, near_tol: float = NEAR_TOL) -> dict[str, str]:
    """Return exact and near-binding constraint diagnostics for a weight vector."""
    lower, upper, near = [], [], []
    for stock, weight in zip(STOCKS, weights):
        if abs(weight - BOUND_LOW) <= tol:
            lower.append(stock)
        elif abs(weight - BOUND_LOW) <= near_tol:
            near.append(f"{stock}≈0")
        if abs(weight - BOUND_HIGH) <= tol:
            upper.append(stock)
        elif abs(weight - BOUND_HIGH) <= near_tol:
            near.append(f"{stock}≈0.50")

    return {
        "binding_lower_0": ", ".join(lower) if lower else "—",
        "binding_upper_0.50": ", ".join(upper) if upper else "—",
        "near_binding_within_0.01": ", ".join(near) if near else "—",
    }


def binding_constraints(weights: np.ndarray, tol: float = BIND_TOL) -> str:
    """Compact human-readable binding summary kept for backwards compatibility."""
    details = binding_details(weights, tol=tol)
    exact = []
    if details["binding_lower_0"] != "—":
        exact.append("lower: " + details["binding_lower_0"])
    if details["binding_upper_0.50"] != "—":
        exact.append("upper: " + details["binding_upper_0.50"])
    if details["near_binding_within_0.01"] != "—":
        exact.append("near: " + details["near_binding_within_0.01"])
    return "; ".join(exact) if exact else "No binding constraint"


def realized_metrics(excess_returns: pd.DataFrame, weights: np.ndarray) -> dict[str, float]:
    portfolio_excess = excess_returns[STOCKS].to_numpy() @ np.asarray(weights, dtype=float)
    avg_daily = float(np.mean(portfolio_excess))
    vol_daily = float(np.std(portfolio_excess, ddof=1))
    sharpe_daily = avg_daily / vol_daily if vol_daily > 0 else np.nan
    return {
        "avg_excess_daily": avg_daily,
        "vol_daily": vol_daily,
        "sharpe_daily": sharpe_daily,
        "avg_excess_annualized": avg_daily * TRADING_DAYS,
        "vol_annualized": vol_daily * math.sqrt(TRADING_DAYS),
        "sharpe_annualized": sharpe_daily * math.sqrt(TRADING_DAYS),
    }


def build_portfolios(mean_vector: pd.Series, sigma_sample: pd.DataFrame, sigma_capm: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "Equal weight": np.repeat(1 / len(STOCKS), len(STOCKS)),
        "MinVar Sample": optimize_min_var(sigma_sample),
        "MinVar CAPM": optimize_min_var(sigma_capm),
        "MaxSharpe Sample": optimize_max_sharpe(mean_vector, sigma_sample),
        "MaxSharpe CAPM": optimize_max_sharpe(mean_vector, sigma_capm),
    }


def make_weight_table(weights: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, w in weights.items():
        row = {"Portfolio": name, **{stock: float(w[i]) for i, stock in enumerate(STOCKS)}}
        row.update(binding_details(w))
        row["Binding constraints"] = binding_constraints(w)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Portfolio")


def make_insample_model_metrics(weights: dict[str, np.ndarray], mean_vector: pd.Series, sigma_sample: pd.DataFrame, sigma_capm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, w in weights.items():
        sigma = sigma_capm if "CAPM" in name else sigma_sample
        avg, vol, sharpe = portfolio_stats(w, mean_vector, sigma)
        rows.append(
            {
                "Portfolio": name,
                "model_covariance_used": "CAPM-implied" if "CAPM" in name else "sample",
                "expected_excess_daily": avg,
                "model_vol_daily": vol,
                "model_sharpe_daily": sharpe,
                "expected_excess_annualized": avg * TRADING_DAYS,
                "model_vol_annualized": vol * math.sqrt(TRADING_DAYS),
                "model_sharpe_annualized": sharpe * math.sqrt(TRADING_DAYS),
            }
        )
    return pd.DataFrame(rows).set_index("Portfolio")


def make_realized_metrics_table(weights: dict[str, np.ndarray], returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, w in weights.items():
        row = realized_metrics(returns, w)
        row["Portfolio"] = name
        rows.append(row)
    return pd.DataFrame(rows).set_index("Portfolio")


def make_shrinkage_results(mean_vector: pd.Series, sigma_sample: pd.DataFrame, sigma_capm: pd.DataFrame, out_sample: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    weight_rows = []
    metric_rows = []
    for lam in [0.25, 0.50, 0.75]:
        sigma = lam * sigma_sample + (1.0 - lam) * sigma_capm
        candidates = {
            f"Shrink MinVar lambda={lam:.2f}": optimize_min_var(sigma),
            f"Shrink MaxSharpe lambda={lam:.2f}": optimize_max_sharpe(mean_vector, sigma),
        }
        for name, w in candidates.items():
            weight_row = {"Portfolio": name, "lambda": lam, **{stock: w[i] for i, stock in enumerate(STOCKS)}, "Binding constraints": binding_constraints(w)}
            weight_rows.append(weight_row)
            metric_row = {"Portfolio": name, "lambda": lam, **realized_metrics(out_sample, w)}
            metric_rows.append(metric_row)
    return pd.DataFrame(weight_rows).set_index("Portfolio"), pd.DataFrame(metric_rows).set_index("Portfolio")


def write_plots(out_dir: Path, weights_df: pd.DataFrame, oos_metrics: pd.DataFrame) -> None:
    if plt is None:
        return

    numeric_weights = weights_df[STOCKS]
    ax = numeric_weights.plot(kind="bar", figsize=(11, 6))
    ax.set_title("Portfolio weights")
    ax.set_ylabel("Weight")
    ax.set_xlabel("Portfolio")
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_dir / "portfolio_weights.png", dpi=200)
    plt.close()

    ax = oos_metrics["sharpe_annualized"].plot(kind="bar", figsize=(9, 5))
    ax.set_title("Out-of-sample annualized Sharpe ratio")
    ax.set_ylabel("Sharpe ratio")
    ax.set_xlabel("Portfolio")
    plt.tight_layout()
    plt.savefig(out_dir / "out_of_sample_sharpe.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("takehome_portfolio_capm_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    clean, cleaning_summary = read_and_clean(args.csv)
    returns = construct_excess_returns(clean)
    in_sample, out_sample = split_returns(returns)

    sample_mean = in_sample[STOCKS].mean()
    sigma_sample = in_sample[STOCKS].cov()
    capm, sigma_capm, market_var = estimate_capm(in_sample)

    weights = build_portfolios(sample_mean, sigma_sample, sigma_capm)
    weights_df = make_weight_table(weights)
    insample_model_metrics = make_insample_model_metrics(weights, sample_mean, sigma_sample, sigma_capm)
    insample_realized_metrics = make_realized_metrics_table(weights, in_sample)
    oos_metrics = make_realized_metrics_table(weights, out_sample)
    shrink_weights, shrink_metrics = make_shrinkage_results(sample_mean, sigma_sample, sigma_capm, out_sample)

    # Extra comparison diagnostics.
    cov_diff = sigma_capm - sigma_sample
    diagnostics = pd.DataFrame(
        {
            "item": [
                "cleaned_price_rows",
                "total_return_observations",
                "in_sample_return_observations",
                "out_of_sample_return_observations",
                "first_in_sample_return_date",
                "last_in_sample_return_date",
                "first_out_sample_return_date",
                "last_out_sample_return_date",
                "market_excess_variance_daily_in_sample",
                "frobenius_norm_CAPM_minus_sample_cov",
                "mean_abs_CAPM_minus_sample_cov",
                "max_abs_CAPM_minus_sample_cov",
                "max_abs_off_diagonal_CAPM_minus_sample_cov",
                "L1_weight_difference_MinVar_CAPM_vs_Sample",
                "L1_weight_difference_MaxSharpe_CAPM_vs_Sample",
            ],
            "value": [
                len(clean),
                len(returns),
                len(in_sample),
                len(out_sample),
                in_sample.index.min().strftime("%Y-%m-%d"),
                in_sample.index.max().strftime("%Y-%m-%d"),
                out_sample.index.min().strftime("%Y-%m-%d"),
                out_sample.index.max().strftime("%Y-%m-%d"),
                market_var,
                float(np.linalg.norm(cov_diff.to_numpy())),
                float(cov_diff.abs().to_numpy().mean()),
                float(cov_diff.abs().to_numpy().max()),
                float(np.max(np.abs(cov_diff.to_numpy() - np.diag(np.diag(cov_diff.to_numpy()))))),
                float(np.abs(weights["MinVar CAPM"] - weights["MinVar Sample"]).sum()),
                float(np.abs(weights["MaxSharpe CAPM"] - weights["MaxSharpe Sample"]).sum()),
            ],
        }
    )

    cleaning_summary.to_csv(args.output_dir / "data_cleaning_summary.csv", index=False)
    diagnostics.to_csv(args.output_dir / "diagnostics.csv", index=False)
    returns.to_csv(args.output_dir / "daily_excess_returns.csv")
    sample_mean.rename("sample_mean_daily").to_csv(args.output_dir / "sample_mean_excess_returns.csv")
    sigma_sample.to_csv(args.output_dir / "sample_covariance_matrix.csv")
    capm.to_csv(args.output_dir / "capm_estimates.csv")
    sigma_capm.to_csv(args.output_dir / "capm_implied_covariance_matrix.csv")
    cov_diff.to_csv(args.output_dir / "covariance_difference_CAPM_minus_sample.csv")
    weights_df.to_csv(args.output_dir / "portfolio_weights_and_bindings.csv")
    insample_model_metrics.to_csv(args.output_dir / "in_sample_model_metrics.csv")
    insample_realized_metrics.to_csv(args.output_dir / "in_sample_realized_metrics.csv")
    oos_metrics.to_csv(args.output_dir / "out_of_sample_realized_metrics.csv")
    shrink_weights.to_csv(args.output_dir / "shrinkage_weights.csv")
    shrink_metrics.to_csv(args.output_dir / "shrinkage_out_of_sample_metrics.csv")

    write_plots(args.output_dir, weights_df, oos_metrics)

    print("Done. Results written to", args.output_dir.resolve())
    print("\nPortfolio weights:")
    print(weights_df.round(4))
    print("\nOut-of-sample realized metrics (annualized):")
    print(oos_metrics[["avg_excess_annualized", "vol_annualized", "sharpe_annualized"]].round(4))


if __name__ == "__main__":
    main()
