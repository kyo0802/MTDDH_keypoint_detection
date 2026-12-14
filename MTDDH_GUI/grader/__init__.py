"""Helpers for my_prediction.py: DEVICE and load_once (model cache)."""
import os

DEVICE = os.environ.get("MTDDH_DEVICE", "cpu")

_cache = {}


def load_once(loader, *args, **kwargs):
    key = (loader, args, tuple(sorted(kwargs.items())))
    if key not in _cache:
        _cache[key] = loader(*args, **kwargs)
    return _cache[key]

