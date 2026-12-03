"""Validate explicit bounded budgets without coercion or silent clamping."""


def repair_budget(value):
    if type(value) is not int or not 0 <= value <= 2:
        raise ValueError("structured_retries must be an integer in [0, 2]")
    return value


def positive_budget(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + " must be a positive integer")
    return value
