import re
import numpy as np
import pandas as pd

def _convert_japanese_era2gregorian(date_str: str) -> str | None:
    """和暦の日付を西暦に変換する関数"""
    
    # 元号と対応する西暦の開始年
    era_map: dict[str, int] = {
        "S": 1925,  # 昭和1年は1926年
        "H": 1988,  # 平成1年は1989年
        "R": 2018   # 令和1年は2019年
    }

    # 正規表現で元号・年・月・日を抽出
    match: re.Match | None = re.match(r"(S|H|R)(\d+)\.(\d+)\.(\d+)", date_str)
    
    if match:
        era: str
        year: int
        month: int
        day: int
        
        era, year_str, month_str, day_str = match.groups()
        year = int(year_str)
        month = int(month_str)
        day = int(day_str)

        # 西暦の計算
        gregorian_year: int = era_map[era] + year
        
        return f"{gregorian_year}.{month}.{day}"
    
    return None  # 変換できない場合

def load_jgb_ytm(path: str) -> pd.DataFrame:
    """
    国債金利情報の利回りデータを読み込む。
    """
    # 前処理に使う関数の読込み
    historical_ytms = pd.read_csv(path, encoding='shift-jis', header=1)
    historical_ytms['基準日'] = historical_ytms['基準日'].apply(_convert_japanese_era2gregorian)
    historical_ytms['基準日'] = pd.to_datetime(historical_ytms['基準日'], format='%Y.%m.%d')
    historical_ytms.set_index('基準日', inplace=True)

    # データのクリーンアップ
    historical_ytms.replace('-', np.nan, inplace=True)
    historical_ytms.dropna(inplace=True)

    return historical_ytms


def load_equity_price(path: str) -> pd.DataFrame:
    """
    ACWI円建投信の日次基準価額を読み込む。
    """
    df = pd.read_csv(path, encoding="cp932")

    df = df.rename(columns={
        "年月日": "date",
        "基準価額（円）": "price",
    })

    df["date"] = pd.to_datetime(df["date"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    return (
        df[["date", "price"]]
        .dropna()
        .sort_values("date")
        .set_index("date")
    )


def load_risk_free_rate(
    path: str,
    sheet_name: str = "output",
) -> pd.DataFrame:
    """
    個人向け国債変動10年の年率金利データを読み込む。
    """
    df = pd.read_excel(path, sheet_name=sheet_name)

    df = df.rename(columns={
        "Date": "date",
        "Rate": "rf_rate",
    })

    df["date"] = pd.to_datetime(df["date"])
    df["rf_rate"] = pd.to_numeric(df["rf_rate"], errors="coerce")

    return (
        df[["date", "rf_rate"]]
        .dropna()
        .sort_values("date")
        .set_index("date")
    )


def add_stock_prices(
    bond_monthly_prices: pd.DataFrame,
    equity: pd.DataFrame
) -> pd.DataFrame:
    """
    ACWI日次価格と債券月末価格を結合し、
    月次バックテスト用の価格DataFrameを作成する。

    Parameters
    ----------
    equity : pd.DataFrame
        indexが日付、price列を持つACWI日次価格。

    bond_monthly_prices : pd.DataFrame
        indexが月末営業日、JGB2Y, JGB5Y, JGB10Y列を持つ債券価格。

    Returns
    -------
    pd.DataFrame
        indexが月末営業日、ACWI, JGB2Y, JGB5Y, JGB10Y列を持つDataFrame。
    """
    equity = equity.copy().sort_index()
    equity.index = pd.to_datetime(equity.index)

    bonds = bond_monthly_prices.copy().sort_index()
    bonds.index = pd.to_datetime(bonds.index)

    equity_monthly = (
        equity[["price"]]
        .reindex(bonds.index, method="ffill")
        .rename(columns={"price": "ACWI"})
    )

    monthly_prices = pd.concat(
        [
            equity_monthly,
            bonds[["JGB2Y", "JGB5Y", "JGB10Y"]],
        ],
        axis=1,
    )

    return monthly_prices.dropna()


def add_risk_free_price(
    monthly_prices: pd.DataFrame,
    rf_monthly: pd.DataFrame,
    initial_price: float = 100.0
) -> pd.DataFrame:
    """
    monthly_prices に無リスク資産の累積価格系列を追加する。

    Parameters
    ----------
    monthly_prices : pd.DataFrame
        index が月末営業日の価格 DataFrame。
        例: ACWI, JGB2Y, JGB5Y, JGB10Y を列に持つ。
    rf_monthly : pd.DataFrame
        index が monthly_prices と同じ月末営業日の DataFrame。
        rf_rate 列に年率の無リスク金利を持つ。
    initial_price : float, default 100.0
        無リスク資産の開始価格。

    Returns
    -------
    pd.DataFrame
        RiskFree 列を追加した DataFrame。
        RiskFree は、初月を initial_price とし、2か月目以降に月次無リスクリターンを累積した価格系列。
    """
    monthly_prices = monthly_prices.copy().sort_index()
    monthly_prices.index = pd.to_datetime(monthly_prices.index)

    rf = rf_monthly.copy().sort_index()
    rf.index = pd.to_datetime(rf.index)

    # monthly_prices と同じ月末営業日の rf_rate を直接取得する
    rf_rate = rf["rf_rate"].reindex(monthly_prices.index)

    if rf_rate.isna().any():
        missing_dates = rf_rate[rf_rate.isna()].index
        raise ValueError(f"rf_monthly に存在しない月末日があります: {missing_dates.tolist()}")

    # 年率金利を月次リターンに変換
    rf_monthly_return = (1.0 + rf_rate) ** (1.0 / 12.0) - 1.0

    # 最初の月末を initial_price にするため、初月のリターンは0にする
    rf_monthly_return.iloc[0] = 0.0

    monthly_prices["RiskFree"] = initial_price * (1.0 + rf_monthly_return).cumprod()

    return monthly_prices