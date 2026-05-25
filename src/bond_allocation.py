import numpy as np
import pandas as pd


def _parse_yield_regime(regime: str) -> list[str]:
    """
    金利レジーム文字列を、スコア表で使う3要素に分解する。

    Example
    -------
    "rate_up_flattening_high_vol"
    -> ["rate_up", "flattening", "high_vol"]
    """
    if "rate_up" in regime:
        rate_part = "rate_up"
    elif "rate_down" in regime:
        rate_part = "rate_down"
    else:
        raise ValueError(f"Unknown rate direction in regime: {regime}")

    if "steepening" in regime:
        curve_part = "steepening"
    elif "flattening" in regime:
        curve_part = "flattening"
    else:
        raise ValueError(f"Unknown curve shape in regime: {regime}")

    if "high_vol" in regime:
        vol_part = "high_vol"
    elif "low_vol" in regime:
        vol_part = "low_vol"
    else:
        raise ValueError(f"Unknown volatility regime in regime: {regime}")

    return [rate_part, curve_part, vol_part]


def _calc_bond_score(
    regime: str,
    score_table: pd.DataFrame,
) -> pd.Series:
    """
    金利レジームに基づいて、JGB2Y, JGB5Y, JGB10Y の合計スコアを計算する。
    """
    parts = _parse_yield_regime(regime)

    missing_parts = set(parts) - set(score_table.index)
    if missing_parts:
        raise ValueError(f"score_tableに存在しないレジーム要素があります: {missing_parts}")

    required_cols = ["JGB2Y", "JGB5Y", "JGB10Y"]
    missing_cols = set(required_cols) - set(score_table.columns)
    if missing_cols:
        raise ValueError(f"score_tableに必要な列がありません: {missing_cols}")

    score = score_table.loc[parts, required_cols].sum(axis=0)

    if not np.isclose(score.sum(), 30.0):
        raise ValueError(f"Total score must be 30, but got {score.sum()}.")

    return score


def _score_to_weight(score: pd.Series) -> pd.Series:
    """
    合計スコアを債券ラダー内ウェイトに変換する。
    """
    total_score = score.sum()

    if total_score <= 0:
        raise ValueError("Total score must be positive.")

    return score / total_score


def allocate_bond_ladder(
    regime: str,
    equity_weight: float,
    score_table: pd.DataFrame,
) -> pd.DataFrame:
    """
    株式比率を固定したうえで、残りを2年・5年・10年の債券ラダーに配分する。

    Parameters
    ----------
    regime : str
        投資判断日時点の金利レジーム。
        例: "rate_up_flattening_high_vol"

    equity_weight : float
        株式比率。

    score_table : pd.DataFrame
        indexがレジーム要素、columnsがJGB2Y, JGB5Y, JGB10Yのスコア表。

    Returns
    -------
    pd.DataFrame
        indexがACWI, JGB2Y, JGB5Y, JGB10YのDataFrame。
        columns:
            - bond_score
            - bond_ladder_weight
            - portfolio_weight
    """
    if not 0.0 <= equity_weight <= 1.0:
        raise ValueError("equity_weight must be between 0 and 1.")

    bond_weight = 1.0 - equity_weight

    score = _calc_bond_score(
        regime=regime,
        score_table=score_table,
    )

    bond_ladder_weight = _score_to_weight(score)

    result = pd.DataFrame(
        index=["ACWI", "JGB2Y", "JGB5Y", "JGB10Y"],
        columns=["bond_score", "bond_ladder_weight", "portfolio_weight"],
        dtype=float,
    )

    result.loc["ACWI", "portfolio_weight"] = equity_weight

    result.loc[["JGB2Y", "JGB5Y", "JGB10Y"], "bond_score"] = score
    result.loc[["JGB2Y", "JGB5Y", "JGB10Y"], "bond_ladder_weight"] = bond_ladder_weight
    result.loc[["JGB2Y", "JGB5Y", "JGB10Y"], "portfolio_weight"] = (
        bond_weight * bond_ladder_weight
    )

    return result