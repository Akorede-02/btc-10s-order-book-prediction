import numpy as np
import pandas as pd

from src.config import TARGET_MAP, FEATURE_COLS
from src.targets import get_direction, get_future_price
from src.preprocessing import prepare_day
from src.models import make_xgb_model, make_logistic_model

def test_target_map():
    assert TARGET_MAP["down"] == 0
    assert TARGET_MAP["up"] == 1
    assert TARGET_MAP["flat"] == 2


def test_direction_logic():
    current_price = np.array([100, 100, 100])
    future_price = np.array([99, 101, 100])

    direction = get_direction(
        current_price,
        future_price,
    )

    assert list(direction) == [
        "down",
        "up",
        "flat",
    ]


def test_future_price_is_10_rows_ahead():
    mid_price = pd.Series([
        100, 101, 102, 103, 104,
        105, 106, 107, 108, 109,
        110,
    ])

    future_price = get_future_price(
        mid_price,
        horizon=10,
    )

    assert future_price.iloc[0] == 110


def test_future_price_last_10_are_missing():
    mid_price = pd.Series(range(20))

    future_price = get_future_price(
        mid_price,
        horizon=10,
    )

    assert future_price.tail(10).isna().all()


def test_preprocessing_features_have_no_missing_values(tmp_path):
    start_timestamp = (
        pd.Timestamp("2026-01-01", tz="UTC").value // 1000
    )

    data = {
        "timestamp": [],
    }

    for level in range(5):
        data[f"asks[{level}].price"] = []
        data[f"asks[{level}].amount"] = []
        data[f"bids[{level}].price"] = []
        data[f"bids[{level}].amount"] = []

    for second in range(20):
        data["timestamp"].append(
            start_timestamp + second * 1_000_000
        )

        for level in range(5):
            data[f"asks[{level}].price"].append(
                101 + level
            )
            data[f"asks[{level}].amount"].append(1)

            data[f"bids[{level}].price"].append(
                99 - level
            )
            data[f"bids[{level}].amount"].append(1)

    df = pd.DataFrame(data)

    file_path = tmp_path / "test_order_book.csv"
    df.to_csv(file_path, index=False)

    df_model = prepare_day(
        file_path,
        "2026-01-01",
    )

    assert not df_model.empty
    assert df_model[FEATURE_COLS].isna().sum().sum() == 0



def test_xgb_factory_returns_new_model():
    model_1 = make_xgb_model()
    model_2 = make_xgb_model()

    assert model_1 is not model_2


def test_logistic_factory_returns_new_model():
    assert make_logistic_model() is not make_logistic_model()


def make_test_order_book(tmp_path):
    # One snapshot per second, arriving 250 ms after the second starts.
    start = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    for second in range(30):
        row = {"timestamp": start.value // 1000 + second * 1_000_000 + 250_000}
        for level in range(5):
            row[f"asks[{level}].price"] = 101 + second + level
            row[f"bids[{level}].price"] = 99 + second - level
            row[f"asks[{level}].amount"] = 1
            row[f"bids[{level}].amount"] = 1
        rows.append(row)
    path = tmp_path / "order_book.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_no_future_snapshot_used(tmp_path):
    path = make_test_order_book(tmp_path)
    df = prepare_day(path, "2026-01-01")
    grid_timestamp = df["datetime"].dt.as_unit("us").astype("int64")
    assert not df.empty
    assert (df["timestamp"] <= grid_timestamp).all()
    # At 00:00:06, the latest snapshot is from 00:00:05.250.
    row = df.loc[df["datetime"] == pd.Timestamp("2026-01-01 00:00:06", tz="UTC")].iloc[0]
    assert row["mid_price"] == 105


def test_target_matches_exact_10_seconds(tmp_path):
    path = make_test_order_book(tmp_path)
    df = prepare_day(path, "2026-01-01").set_index("datetime")
    # Both times are within the observed part of the synthetic market.
    t = pd.Timestamp("2026-01-01 00:00:06", tz="UTC")
    future_t = t + pd.Timedelta(seconds=10)
    assert df.loc[t, "future_mid_price_10s"] == df.loc[future_t, "mid_price"] == 115
    assert df.loc[t, "target"] == TARGET_MAP["up"]
