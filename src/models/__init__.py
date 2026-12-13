"""Common prediction path for offline scoring and held-out experiments."""

GIGA_VECTORS = frozenset({"eos", "clean", "tail", "middle", "content"})
PREDICT_BATCH_SIZE = 48


def required_models(columns):
    models = (
        "giga" if name in GIGA_VECTORS else name
        for name in columns
        if name not in ("char", "style")
    )
    return list(dict.fromkeys(models))


def predict_from_features(model, texts, feature_cache):
    """Run heads on rows in input order, then apply the saved global threshold."""
    import numpy as np

    scores = []
    heads = model.get("heads", {})
    for name in model["columns"]:
        if name == "char":
            s = heads[name].decision_function(texts)
        elif name == "style":
            from src.features import style_features

            s = heads[name].predict(
                style_features(texts), prediction_type="RawFormulaVal"
            )
        elif name == "e5" or name in GIGA_VECTORS:
            s = heads[name].decision_function(feature_cache[name])
        else:
            s = feature_cache[name]
        s = np.asarray(s, dtype=np.float64)
        if s.shape != (len(texts),) or not np.isfinite(s).all():
            raise ValueError(f"Invalid scores from {name}")
        scores.append(s)
    if model.get("stack") is not None:
        score = model["stack"].decision_function(np.column_stack(scores))
    else:
        if len(scores) != 1:
            raise ValueError("A multi-column prediction requires a fitted stack")
        score = scores[0]
    if not np.isfinite(score).all() or not np.isfinite(model["threshold"]):
        raise ValueError("Nonfinite score or threshold")
    return score, (score >= model["threshold"]).astype(int)
