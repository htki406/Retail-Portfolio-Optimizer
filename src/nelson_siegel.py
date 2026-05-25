from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed


@dataclass
class NelsonSiegelResult:
    """Nelson-Siegelモデルの推定結果。"""
    lambda_: float
    factors: pd.DataFrame
    lambda_sse: pd.Series


def _extract_maturities(columns: pd.Index) -> np.ndarray:
    """列名から満期年限を抽出する。例: '10年' -> 10.0"""
    return np.array(
        [int(str(col).replace("年", "")) for col in columns],
        dtype=float
    )


def _loadings(maturities: np.ndarray, lambda_: float) -> np.ndarray:
    """Nelson-Siegelモデルのローディング行列を作る。"""
    tau = np.asarray(maturities, dtype=float)
    x = np.where(lambda_ * tau == 0, 1e-12, lambda_ * tau)

    level = np.ones_like(tau)
    slope = (1.0 - np.exp(-x)) / x
    curvature = slope - np.exp(-x)

    return np.column_stack([level, slope, curvature])


def _fit_betas(
    zero_rates: np.ndarray,
    maturities: np.ndarray,
    lambda_: float
) -> tuple[np.ndarray, float]:
    """1日分のゼロレートから factors(beta0, beta1, beta2) とSSEを推定する。"""
    y_all = np.asarray(zero_rates, dtype=float)
    mask = np.isfinite(y_all)

    y = y_all[mask]
    tau = maturities[mask]

    if len(y) < 3:
        raise ValueError("Nelson-Siegel推定には3年限以上の有効データが必要です。")

    x = _loadings(tau, lambda_)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)

    resid = y - x @ beta
    sse = float(np.sum(resid ** 2))

    return beta, sse


def _total_sse_for_lambda(
    values: np.ndarray,
    maturities: np.ndarray,
    lambda_: float
) -> float:
    """指定したlambdaの全期間SSEを計算する。"""
    return float(
        sum(
            _fit_betas(values[i, :], maturities, lambda_)[1]
            for i in range(values.shape[0])
        )
    )


def fit_nelson_siegel(
    zeros: pd.DataFrame,
    lambda_min: float = 0.05,
    lambda_max: float = 2.00,
    lambda_num: int = 196,
    n_jobs: int = -1
) -> NelsonSiegelResult:
    """
    ゼロレートDataFrameからNelson-Siegel因子を推定する。

    lambdaは全期間SSEが最小となる値をグリッドサーチで選ぶ。
    """
    if zeros.empty:
        raise ValueError("zeros が空です。")

    if lambda_min <= 0 or lambda_max <= 0 or lambda_min >= lambda_max:
        raise ValueError("lambda_min, lambda_max の指定が不正です。")

    zeros = zeros.copy().sort_index()
    maturities = _extract_maturities(zeros.columns)
    values = zeros.to_numpy(dtype=float)

    lambda_grid = np.linspace(lambda_min, lambda_max, lambda_num)

    sse_values = Parallel(n_jobs=n_jobs)(
        delayed(_total_sse_for_lambda)(values, maturities, lambda_)
        for lambda_ in lambda_grid
    )

    lambda_sse = pd.Series(
        sse_values,
        index=lambda_grid,
        name="total_sse"
    )

    best_lambda = float(lambda_sse.idxmin())

    rows = []
    for date, row in zeros.iterrows():
        beta, sse = _fit_betas(
            zero_rates=row.to_numpy(dtype=float),
            maturities=maturities,
            lambda_=best_lambda
        )

        rows.append({
            "date": date,
            "factor0_level": beta[0],
            "factor1_slope": beta[1],
            "factor2_curvature": beta[2],
            "sse": sse,
        })

    factors = pd.DataFrame(rows).set_index("date")
    factors.index.name = zeros.index.name

    return NelsonSiegelResult(
        lambda_=best_lambda,
        factors=factors,
        lambda_sse=lambda_sse
    )