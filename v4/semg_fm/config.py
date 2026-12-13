"""Validation helpers for training configuration."""


def aligned_window_samples(name: str, duration_ms: float, patch_samples: int) -> int:
    """Validate a positive canonical 2 kHz window and return its exact sample count."""
    if type(patch_samples) is not int or patch_samples < 2:
        raise ValueError("model.patch_samples must be an integer of at least two samples")
    if type(duration_ms) not in (int, float) or duration_ms <= 0 or (duration_ms * 2) % patch_samples != 0:
        raise ValueError(f"{name} must produce a positive whole number of patches at 2000 Hz")
    return int(duration_ms * 2)


def validate_devices(devices: int | str) -> None:
    """Validate a Lightning device count, allowing automatic selection."""
    if devices == "auto":
        return
    if isinstance(devices, bool) or not isinstance(devices, int) or not 1 <= devices <= 8:
        raise ValueError("devices must be 'auto' or an integer from 1 through 8")


def validate_seed(seed: int) -> None:
    """Require an explicit non-negative integral random seed."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
