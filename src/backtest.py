import pandas as pd
import QuantLib as ql


def _calc_coupon_per_100(
    bond: ql.Bond,
    start_date: ql.Date,
    end_date: ql.Date,
) -> float:
    """
    指定期間内に受け取るクーポンを100額面あたりで計算する。
    """
    coupon = 0.0

    for cashflow in bond.cashflows():
        cashflow_date = cashflow.date()

        if not (start_date < cashflow_date <= end_date):
            continue

        # 償還元本を除外し、クーポンのみ集計する
        if ql.as_coupon(cashflow) is not None:
            coupon += cashflow.amount()

    return coupon


def _make_monthly_rf_return(
    rf_monthly: pd.DataFrame,
    target_index: pd.DatetimeIndex,
) -> pd.Series:
    """
    月次の年率無リスク金利を月次リターンへ変換する。

    日付の完全一致ではなく、年月で対応させる。
    """
    rf = rf_monthly.copy().sort_index()
    rf.index = pd.to_datetime(rf.index)

    rf_by_month = rf.copy()
    rf_by_month.index = rf_by_month.index.to_period("M")
    rf_by_month = rf_by_month.groupby(level=0).last()

    target_month = pd.Index(target_index).to_period("M")
    rf_rate = rf_by_month["rf_rate"].reindex(target_month)

    if rf_rate.isna().any():
        missing_months = rf_rate[rf_rate.isna()].index.astype(str).tolist()
        raise ValueError(f"rf_monthly に存在しない年月があります: {missing_months}")

    rf_return = (1.0 + rf_rate.to_numpy()) ** (1.0 / 12.0) - 1.0

    return pd.Series(
        rf_return,
        index=target_index,
        name="rf_monthly_return",
    )


def add_coupon_prices(
    monthly_prices: pd.DataFrame,
    bonds: dict[str, ql.Bond],
    rf_monthly: pd.DataFrame,
) -> pd.DataFrame:
    """
    monthly_prices に年限別のクーポン、クーポン再投資価格、利息込み価格を追加する。

    追加する列:
    - JGB2Y_coupon
    - JGB5Y_coupon
    - JGB10Y_coupon
    - JGB2Y_coupon_price
    - JGB5Y_coupon_price
    - JGB10Y_coupon_price
    - JGB2Y_total_price
    - JGB5Y_total_price
    - JGB10Y_total_price
    """
    bond_assets = ["JGB2Y", "JGB5Y", "JGB10Y"]

    required_price_cols = ["ACWI", "JGB2Y", "JGB5Y", "JGB10Y", "RiskFree"]
    missing_price_cols = set(required_price_cols) - set(monthly_prices.columns)
    if missing_price_cols:
        raise ValueError(f"monthly_prices に必要な列がありません: {missing_price_cols}")

    missing_bonds = set(bond_assets) - set(bonds.keys())
    if missing_bonds:
        raise ValueError(f"bonds に必要な債券がありません: {missing_bonds}")

    result = monthly_prices.copy().sort_index()
    result.index = pd.to_datetime(result.index)

    rf_return = _make_monthly_rf_return(
        rf_monthly=rf_monthly,
        target_index=result.index,
    )

    coupon_prices = {asset: 0.0 for asset in bond_assets}

    # 初月は「初月月初の前日」から初月末までを集計対象にする
    previous_date = ql.Date.from_date(
        (result.index[0] - pd.offsets.MonthBegin(1)).date()
    )

    for date in result.index:
        end_date = ql.Date.from_date(date.date())

        for asset in bond_assets:
            coupon = _calc_coupon_per_100(
                bond=bonds[asset],
                start_date=previous_date,
                end_date=end_date,
            )

            coupon_prices[asset] = (
                coupon_prices[asset] * (1.0 + rf_return.loc[date])
                + coupon
            )

            result.loc[date, f"{asset}_coupon"] = coupon
            result.loc[date, f"{asset}_coupon_price"] = coupon_prices[asset]
            result.loc[date, f"{asset}_total_price"] = (
                result.loc[date, asset]
                + result.loc[date, f"{asset}_coupon_price"]
            )

        previous_date = end_date

    output_columns = [
        "ACWI",
        "JGB2Y",
        "JGB5Y",
        "JGB10Y",
        "RiskFree",
        "JGB2Y_coupon",
        "JGB5Y_coupon",
        "JGB10Y_coupon",
        "JGB2Y_coupon_price",
        "JGB5Y_coupon_price",
        "JGB10Y_coupon_price",
        "JGB2Y_total_price",
        "JGB5Y_total_price",
        "JGB10Y_total_price",
    ]

    return result[output_columns]