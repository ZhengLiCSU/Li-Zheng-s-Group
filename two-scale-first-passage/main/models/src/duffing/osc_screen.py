import os
import sys
from functools import lru_cache

import numpy as np
from osc_band import DDD
from osc_band import mid
from osc_band import nom
from osc_band import th


@lru_cache(None)
def physics():
    sys.path.insert(0, str(DDD))
    os.chdir(DDD)
    import screen

    assert np.array_equal(screen.levels, th)
    return screen
