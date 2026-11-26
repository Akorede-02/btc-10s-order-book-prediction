import pandas as pd

from src.config import FEATURE_COLS, TARGET_MAP
from src.targets import get_direction, get_future_price

def prepare_day(file_path, day, feature_cols=FEATURE_COLS):
    df = pd.read_csv(file_path)

    df["datetime"] = pd.to_datetime(
        df["timestamp"],
        unit="us",
        utc=True,
    )
    df = df.sort_values("datetime")

    start = pd.Timestamp(day, tz="UTC")
    end = start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    time_grid = pd.DataFrame({
        "datetime": pd.date_range(
            start=start,
            end=end,
            freq="1s",
        )
    })

    df_1s = pd.merge_asof(
        time_grid,
        df,
        on="datetime",
        direction="backward",
    )

    # Current market state
    df_1s["mid_price"] = (
        df_1s["asks[0].price"] + df_1s["bids[0].price"]
    ) / 2

    df_1s["spread"] = (
        df_1s["asks[0].price"] - df_1s["bids[0].price"]
    )

    df_1s["top_level_imbalance"] = (
        df_1s["bids[0].amount"] - df_1s["asks[0].amount"]
    ) / (
        df_1s["bids[0].amount"] + df_1s["asks[0].amount"]
    )

    bid_cols = [f"bids[{i}].amount" for i in range(5)]
    ask_cols = [f"asks[{i}].amount" for i in range(5)]

    df_1s["bid_depth_5"] = df_1s[bid_cols].sum(axis=1)
    df_1s["ask_depth_5"] = df_1s[ask_cols].sum(axis=1)

    df_1s["book_imbalance_5"] = (
        df_1s["bid_depth_5"] - df_1s["ask_depth_5"]
    ) / (
        df_1s["bid_depth_5"] + df_1s["ask_depth_5"]
    )

    df_1s["microprice"] = (
        df_1s["asks[0].price"] * df_1s["bids[0].amount"]
        + df_1s["bids[0].price"] * df_1s["asks[0].amount"]
    ) / (
        df_1s["bids[0].amount"] + df_1s["asks[0].amount"]
    )

    df_1s["microprice_deviation"] = (
        df_1s["microprice"] - df_1s["mid_price"]
    )

    # Backward-looking changes
    df_1s["mid_price_change_1s"] = df_1s["mid_price"].diff(1)
    df_1s["mid_price_change_5s"] = df_1s["mid_price"].diff(5)

    df_1s["top_imbalance_change_1s"] = (
        df_1s["top_level_imbalance"].diff(1)
    )

    df_1s["book_imbalance_change_1s"] = (
        df_1s["book_imbalance_5"].diff(1)
    )

    df_1s["book_imbalance_change_5s"] = (
        df_1s["book_imbalance_5"].diff(5)
    )

    # Exact 10-second-ahead target because the dataframe is on a 1-second grid
    df_1s["future_mid_price_10s"] = get_future_price(
    df_1s["mid_price"],
    horizon=10,
)

    df_1s["direction_10s"] = get_direction(
    df_1s["mid_price"],
    df_1s["future_mid_price_10s"],
)


    df_model = df_1s.dropna(
        subset=feature_cols + ["future_mid_price_10s"]
    ).copy()

    df_model["target"] = (
        df_model["direction_10s"].map(TARGET_MAP)
    )

    return df_model