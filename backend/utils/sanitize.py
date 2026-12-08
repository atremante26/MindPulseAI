import math

def sanitize_floats(obj):
    """
    Recursively replace NaN and +/-inf floats with None so the result is JSON compliant.

    :param obj: A dict, list, tuple, or scalar value.
    :returns: The same structure with non-finite floats replaced by None.
    """
    if isinstance(obj, dict):
        return {key: sanitize_floats(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_floats(value) for value in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj
