import numpy as np
import pandas as pd


def calc_port_performance(
    monthly_prices: pd.DataFrame,
    portfolio_weight: pd.Series,
    initial_value: float = 100.0
) -> pd.Series:
    """
    投資比率に基づいて、月次ポートフォリオ価格指数を計算する。

    Parameters
    ----------
    monthly_prices : pd.DataFrame
        月末営業日をindexに持つ価格DataFrame。
        以下の列を持つ前提。
        - ACWI
        - JGB2Y_total_price
        - JGB5Y_total_price
        - JGB10Y_total_price
        - RiskFree

    portfolio_weight : pd.Series
        投資比率。
        indexには ACWI, JGB2Y, JGB5Y, JGB10Y, RiskFree のいずれかを指定する。

        例:
        - レジームベースポートフォリオ:
          bond_ladder["portfolio_weight"].dropna()
        - ACWI 100%:
          pd.Series({"ACWI": 1.0})
        - RiskFree 100%:
          pd.Series({"RiskFree": 1.0})

    initial_value : float, default 100.0
        初期価格指数。

    Returns
    -------
    pd.Series
        月次ポートフォリオ価格指数。
    """
    prices = monthly_prices.copy().sort_index()
    prices.index = pd.to_datetime(prices.index)

    price_map: dict[str, str] = {
        "ACWI": "ACWI",
        "JGB2Y": "JGB2Y_total_price",
        "JGB5Y": "JGB5Y_total_price",
        "JGB10Y": "JGB10Y_total_price",
        "RiskFree": "RiskFree",
    }

    weight = portfolio_weight.dropna().copy().astype(float)

    unknown_assets = set(weight.index) - set(price_map.keys())
    if unknown_assets:
        raise ValueError(f"Unknown asset names: {unknown_assets}")

    selected_columns = [price_map[asset] for asset in weight.index]

    missing_columns = set(selected_columns) - set(prices.columns)
    if missing_columns:
        raise ValueError(f"monthly_prices に存在しない列があります: {missing_columns}")

    weight = weight / weight.sum()

    asset_prices = prices[selected_columns].copy()
    asset_prices.columns = weight.index

    normalized_assets = asset_prices / asset_prices.iloc[0] * initial_value

    port_index = (normalized_assets * weight).sum(axis=1)
    port_index.name = "Portfolio"

    return port_index


def make_regime_summary(
    decision_date: str,
    decision_regime: str,
) -> pd.DataFrame:
    '''
    投資判断日と金利局面を表示用の表に整理する。

    Parameters
    ----------
    decision_date : str
        投資判断日。
    decision_regime : str
        金利局面。
        例: 'rate_up_flattening_high_vol'

    Returns
    -------
    pd.DataFrame
        投資判断日、金利局面、金利方向、カーブ形状、ボラティリティを整理した表。
    '''
    if 'rate_up' in decision_regime:
        rate_direction = '金利上昇'
    elif 'rate_down' in decision_regime:
        rate_direction = '金利低下'
    else:
        rate_direction = '不明'

    if 'steepening' in decision_regime:
        curve_shape = 'スティープ化'
    elif 'flattening' in decision_regime:
        curve_shape = 'フラット化'
    else:
        curve_shape = '不明'

    if 'high_vol' in decision_regime:
        volatility = '高ボラティリティ'
    elif 'low_vol' in decision_regime:
        volatility = '低ボラティリティ'
    else:
        volatility = '不明'

    return pd.DataFrame({
        '項目': [
            '投資判断日',
            '金利方向',
            'カーブ形状',
            'ボラティリティ',
        ],
        '内容': [
            pd.Timestamp(decision_date).strftime('%Y-%m-%d'),
            rate_direction,
            curve_shape,
            volatility,
        ],
    })


def make_performance_summary(performance: pd.DataFrame) -> pd.DataFrame:
    '''
    パフォーマンス指標を計算する。

    Parameters
    ----------
    performance : pd.DataFrame
        Portfolio, ACWI100, RiskFree100 の価格指数。

    Returns
    -------
    pd.DataFrame
        累積リターン、年率リターン、年率ボラティリティ、
        シャープレシオ、最大ドローダウンの表。
    '''
    returns = performance.pct_change().dropna()

    n_months = len(returns)
    years = n_months / 12.0

    cumulative_return = performance.iloc[-1] / performance.iloc[0] - 1.0

    annual_return = (
        performance.iloc[-1] / performance.iloc[0]
    ) ** (1.0 / years) - 1.0

    annual_vol = returns.std() * np.sqrt(12.0)

    sharpe_ratio = (
        returns.mean()
        / returns.std()
        * np.sqrt(12.0)
    )

    # RiskFree100 の Sharpe Ratio は意味が薄いため NaN とする
    if 'RiskFree100' in sharpe_ratio.index:
        sharpe_ratio.loc['RiskFree100'] = np.nan

    drawdown = performance / performance.cummax() - 1.0
    max_drawdown = drawdown.min()

    summary = pd.DataFrame({
        'cumulative_return': cumulative_return,
        'annual_return': annual_return,
        'annual_vol': annual_vol,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
    })

    return summary


def format_performance_summary(summary: pd.DataFrame) -> pd.DataFrame:
    '''
    パフォーマンス指標を表示用に整形する。
    '''
    formatted = summary.copy()

    pct_cols = [
        'cumulative_return',
        'annual_return',
        'annual_vol',
        'max_drawdown',
    ]

    for col in pct_cols:
        formatted[col] = (formatted[col] * 100).round(2).astype(str) + '%'

    formatted['sharpe_ratio'] = formatted['sharpe_ratio'].round(2)

    return formatted