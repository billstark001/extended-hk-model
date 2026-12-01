"""One positive-integer execution setting, without an arbitrary upper bound."""

import argparse


def validate_concurrency(value: int) -> int:
    """Validate API inputs without coercing booleans, floats or strings."""
    if type(value) is not int or value < 1:
        raise ValueError("concurrency must be a positive integer")
    return value


def parse_concurrency(value: str) -> int:
    """Parse the sole CLI spelling, --concurrency."""
    try:
        return validate_concurrency(int(value))
    except (TypeError, ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError("concurrency must be a positive integer") from error
