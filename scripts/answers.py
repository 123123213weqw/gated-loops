"""Answer extraction and comparison for the generated answers, as scratch_eval.py does it."""

import re

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def norm(x):
    return x.strip().replace(",", "").replace("$", "").replace("{", "").replace("}", "").rstrip(".")


def extract(text):
    """the content of the last boxed answer, or the last number written"""
    k = text.rfind("\\boxed{")
    if k >= 0:
        depth, j = 0, k + len("\\boxed")
        while j < len(text):
            depth += (text[j] == "{") - (text[j] == "}")
            if depth == 0:
                break
            j += 1
        inner = text[k + len("\\boxed{"):j]
        if inner.strip():
            return norm(inner)
    nums = NUM.findall(text)
    return norm(nums[-1]) if nums else ""


def same(a, b):
    a, b = norm(a), norm(b)
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-6 * max(1.0, abs(float(b)))
    except ValueError:
        return False


