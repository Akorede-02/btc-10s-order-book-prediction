import numpy as np

def get_future_price(mid_price, horizon=10):
    return mid_price.shift(-horizon)


def get_direction(current_price, future_price):
    return np.select(
        [
            future_price > current_price,
            future_price < current_price,
        ],
        ["up", "down"],
        default="flat",
    )

