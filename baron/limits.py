"""Baron v1: checks bank and pitch against safe limits."""
from dataclasses import dataclass


@dataclass
class LimitStatus:
    name: str
    use_value: float  # the limit Magnus should respect
    current: float    # what the plane is doing right now
    warning: float    # 0 = far from limit, 1 = at the limit, above 1 = past it


# Placeholder starting limits (degrees). Conservative on purpose.
DEFAULT_LIMITS = {"bank_deg": 45.0, "pitch_deg": 25.0}


def check_limit(name, current, use_value):
    warning = abs(current) / use_value
    return LimitStatus(name, use_value, current, round(warning, 2))


def check_all(bank_deg, pitch_deg, limits=DEFAULT_LIMITS):
    return [
        check_limit("bank_deg", bank_deg, limits["bank_deg"]),
        check_limit("pitch_deg", pitch_deg, limits["pitch_deg"]),
    ]


if __name__ == "__main__":
    for status in check_all(bank_deg=30, pitch_deg=-10):
        print(status)