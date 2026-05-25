import jpholiday
import pandas as pd

# 年末年始の休業日を判定する関数
def is_new_year_holiday(date: pd.Timestamp) -> bool:
    return (
        (date.month == 12 and date.day == 31)
        or (date.month == 1 and date.day in [1, 2, 3])
    )

# 日本の営業日を判定する関数
def is_business_day(date: pd.Timestamp) -> bool:
    """
    土日・祝日・年末年始休業日はFalse。
    """
    if date.weekday() >= 5:
        return False

    if jpholiday.is_holiday(date.date()):
        return False

    if is_new_year_holiday(date):
        return False

    return True

# 指定期間の各月の月末営業日を取得する関数
def get_month_end_business_days(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp
) -> pd.DatetimeIndex:
    """
    指定期間の各月について、日本の月末営業日を取得する。

    Parameters
    ----------
    start_date : pd.Timestamp
        開始日。
    end_date : pd.Timestamp
        終了日。

    Returns
    -------
    pd.DatetimeIndex
        各月の月末営業日。
    """
    month_ends = pd.date_range(start_date, end_date, freq="ME")

    business_days = []

    for month_end in month_ends:
        date = month_end

        # 月末日が休日なら、営業日になるまで1日ずつ戻る
        while not is_business_day(date):
            date -= pd.Timedelta(days=1)

        business_days.append(date)

    return pd.DatetimeIndex(business_days)

