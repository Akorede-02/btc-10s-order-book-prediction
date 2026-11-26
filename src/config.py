TARGET_MAP = {
    "down": 0,
    "up": 1,
    "flat": 2,
}

FEATURE_COLS = [
    "spread",
    "bid_depth_5",
    "ask_depth_5",
    "top_level_imbalance",
    "book_imbalance_5",
    "microprice_deviation",
    "mid_price_change_1s",
    "mid_price_change_5s",
    "top_imbalance_change_1s",
    "book_imbalance_change_1s",
    "book_imbalance_change_5s",
]

XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.05,
    "random_state": 42,
}