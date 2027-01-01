from functools import lru_cache

from osc_slices import ORDER
from osc_slices import condparam


@lru_cache(None)
def params():
    return condparam()
