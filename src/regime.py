import numpy as np
import pandas as pd


def make_yield_regime_features(
    factors: pd.DataFrame,
    lookback: int = 20,
    vol_window: int = 60,
    threshold_window: int = 252 * 3,
    vol_quantile: float = 0.70,
) -> pd.DataFrame:
    """
    Nelson-Siegel因子から金利レジーム分類用の特徴量を作成する。

    Parameters
    ----------
    factors : pd.DataFrame
        Nelson-Siegel因子のDataFrame。
        以下の列を持つことを想定する。
        - factor0_level
        - factor1_slope
        - factor2_curvature

    lookback : int, default 20
        金利水準・カーブ傾きの変化を見る営業日数。

    vol_window : int, default 60
        金利ボラティリティを計算するローリング期間。

    threshold_window : int, default 252 * 3
        高ボラ判定用のローリング分位点を計算する期間。

    vol_quantile : float, default 0.70
        高ボラ判定に使う分位点。

    Returns
    -------
    pd.DataFrame
        金利局面分類用の特徴量とregime列を持つDataFrame。
    """
    required_cols = [
        "factor0_level",
        "factor1_slope",
        "factor2_curvature",
    ]

    missing_cols = set(required_cols) - set(factors.columns)
    if missing_cols:
        raise ValueError(f"factorsに必要な列がありません: {missing_cols}")

    beta = factors[required_cols].copy().sort_index()

    features = pd.DataFrame(index=beta.index)

    # 金利カーブの状態変数
    features["level"] = beta["factor0_level"]

    # factor1は長短スプレッドと符号が逆になりやすいため、
    # 「上がればスティープ化」と解釈しやすいように符号を反転する。
    features["slope"] = -beta["factor1_slope"]

    features["curvature"] = beta["factor2_curvature"]

    # 過去lookback営業日の変化
    features["d_level"] = features["level"].diff(lookback)
    features["d_slope"] = features["slope"].diff(lookback)
    features["d_curvature"] = features["curvature"].diff(lookback)

    # 金利カーブ全体のボラティリティ
    daily_changes = features[["level", "slope", "curvature"]].diff()
    factor_vol = daily_changes.rolling(vol_window).std()
    features["rate_vol"] = factor_vol.mean(axis=1)

    # 過去分布に基づく高ボラ判定閾値
    # shift(1)により、判定当日のrate_volを閾値計算に含めない。
    features["vol_threshold"] = (
        features["rate_vol"]
        .shift(1)
        .rolling(threshold_window)
        .quantile(vol_quantile)
    )

    features["level_regime"] = np.where(
        features["d_level"] > 0,
        "rate_up",
        "rate_down",
    )

    features["slope_regime"] = np.where(
        features["d_slope"] > 0,
        "steepening",
        "flattening",
    )

    features["vol_regime"] = np.where(
        features["rate_vol"] >= features["vol_threshold"],
        "high_vol",
        "low_vol",
    )

    features["regime"] = (
        features["level_regime"]
        + "_"
        + features["slope_regime"]
        + "_"
        + features["vol_regime"]
    )

    features = features.dropna(
        subset=[
            "d_level",
            "d_slope",
            "rate_vol",
            "vol_threshold",
        ]
    )

    return features