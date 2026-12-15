def calibrate(pred: dict | None, bias: float) -> dict | None:
    if pred is None:
        return None
    out = dict(pred)
    out["predicted_in"] = min(1.0, max(0.0, pred["predicted_in"] + bias))
    return out


def path_values(
    pred1: list[dict | None],
    pred2: list[dict | None],
    w1: float = 0.7,
    w2: float = 0.3,
) -> list[float]:
    values = []
    for k, p1 in enumerate(pred1):
        if p1 is None:
            values.append(-1.0)
            continue
        p2 = pred2[k] if pred2 and k < len(pred2) else None
        second = p2["predicted_in"] if p2 is not None else 0.0
        values.append(w1 * p1["predicted_in"] + w2 * second)
    return values


def select(
    pred1: list[dict | None],
    pred2: list[dict | None],
    w1: float = 0.7,
    w2: float = 0.3,
) -> int | None:
    values = path_values(pred1, pred2, w1, w2)
    best = None
    for k, v in enumerate(values):
        if v >= 0 and (best is None or v > values[best]):
            best = k
    return best
