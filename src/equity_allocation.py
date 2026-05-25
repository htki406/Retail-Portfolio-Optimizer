import numpy as np
import pandas as pd

from src.data import load_equity_price, load_risk_free_rate


def _add_daily_risk_free_rate(
    equity: pd.DataFrame,
    risk_free_rate: pd.DataFrame,
) -> pd.DataFrame:
    """
    日次株価データに月次の年率無リスク金利を付与する。

    月中の無リスク金利は横ばいとし、年率から日次金利へ換算する。
    """
    data = pd.merge_asof(
        equity.copy().sort_index(),
        risk_free_rate.copy().sort_index(),
        left_index=True,
        right_index=True,
        direction="backward",
    )

    data["daily_rf"] = (1.0 + data["rf_rate"]) ** (1.0 / 252.0) - 1.0

    return data


def make_equity_excess_returns(
    equity_path: str,
    risk_free_path: str,
    features: pd.DataFrame,
    decision_date: str,
    target_shift: int = 1,
) -> pd.DataFrame:
    """
    ACWIの日次超過リターンと金利レジームを結合する。

    regime_t に対して、t + target_shift の株式超過リターンを対応させる。
    """
    decision_date = pd.Timestamp(decision_date)

    equity = load_equity_price(equity_path)
    risk_free_rate = load_risk_free_rate(risk_free_path)

    data = _add_daily_risk_free_rate(
        equity=equity,
        risk_free_rate=risk_free_rate,
    )

    data["equity_return"] = data["price"].pct_change()
    data["excess_return"] = data["equity_return"] - data["daily_rf"]
    data["target_excess_return"] = data["excess_return"].shift(-target_shift)

    regime = features[["regime"]].copy()
    regime.index = pd.to_datetime(regime.index)

    data = data.join(regime, how="inner")
    data = data.loc[data.index <= decision_date]

    # 投資判断日以降の未来リターンを学習に使わない
    if target_shift > 0:
        data = data.iloc[:-target_shift]

    return data.dropna(
        subset=[
            "regime",
            "equity_return",
            "daily_rf",
            "excess_return",
            "target_excess_return",
        ]
    )


def calc_regime_return_stats(
    data: pd.DataFrame,
    shrink_k: float = 252.0,
) -> pd.DataFrame:
    """
    金利レジームごとに株式超過リターンの平均・ボラティリティを計算する。

    平均リターンは、局面平均と全体平均を可変shrinkageで混合する。
    """
    if shrink_k <= 0:
        raise ValueError("shrink_k must be positive.")

    overall_mean = data["target_excess_return"].mean()

    stats = (
        data
        .groupby("regime")["target_excess_return"]
        .agg(
            n="count",
            regime_mean="mean",
            regime_vol="std",
        )
    )

    stats["overall_mean"] = overall_mean
    stats["regime_weight"] = stats["n"] / (stats["n"] + shrink_k)
    stats["overall_weight"] = 1.0 - stats["regime_weight"]

    stats["shrunk_mean"] = (
        stats["regime_weight"] * stats["regime_mean"]
        + stats["overall_weight"] * stats["overall_mean"]
    )

    return stats


def calc_equity_weights(
    stats: pd.DataFrame,
    risk_aversion: float = 5.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """
    平均分散最適化の解析解から、金利レジームごとの株式比率を計算する。

    w = mu / (risk_aversion * sigma^2)
    """
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive.")

    if min_weight > max_weight:
        raise ValueError("min_weight must be less than or equal to max_weight.")

    result = stats.copy()

    variance = result["regime_vol"] ** 2

    result["raw_weight"] = (
        result["shrunk_mean"]
        / (risk_aversion * variance)
    )

    result["equity_weight"] = result["raw_weight"].clip(
        lower=min_weight,
        upper=max_weight,
    )

    return result


def run_equity_allocation(
    equity_path: str,
    risk_free_path: str,
    features: pd.DataFrame,
    decision_date: str,
    target_shift: int = 1,
    shrink_k: float = 252.0,
    risk_aversion: float = 5.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """
    金利レジームごとの株式比率を計算する。

    Returns
    -------
    pd.DataFrame
        各レジームのリターン統計量と株式比率を持つDataFrame。
    """
    data = make_equity_excess_returns(
        equity_path=equity_path,
        risk_free_path=risk_free_path,
        features=features,
        decision_date=decision_date,
        target_shift=target_shift,
    )

    stats = calc_regime_return_stats(
        data=data,
        shrink_k=shrink_k,
    )

    return calc_equity_weights(
        stats=stats,
        risk_aversion=risk_aversion,
        min_weight=min_weight,
        max_weight=max_weight,
    )


def get_decision_date_equity_weight(
    weights: pd.DataFrame,
    features: pd.DataFrame,
    decision_date: str,
) -> tuple[str, float]:
    """
    投資判断日時点の金利レジームと、そのレジームに対応する株式比率を取得する。

    decision_dateがfeaturesに存在しない場合は、直前営業日のレジームを使う。
    """
    decision_date = pd.Timestamp(decision_date)

    features = features.copy()
    features.index = pd.to_datetime(features.index)

    available_features = features.loc[features.index <= decision_date]

    if available_features.empty:
        raise ValueError("decision_date以前のfeaturesが存在しません。")

    if decision_date in features.index:
        decision_regime = features.loc[decision_date, "regime"]
    else:
        decision_regime = available_features["regime"].iloc[-1]

    if decision_regime not in weights.index:
        raise ValueError(f"weightsにdecision_regimeが存在しません: {decision_regime}")

    decision_weight = float(weights.loc[decision_regime, "equity_weight"])

    return decision_regime, decision_weight