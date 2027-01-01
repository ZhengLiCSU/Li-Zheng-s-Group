import json
import time
from functools import lru_cache

from design import D
from fc_opt import nom
from fd_online import M
from fd_online import union
from joint_fit import apply, folder

HNAMES = ["Normal"]


@lru_cache(None)
def get_laws(n, h):
    return json.loads((folder / f"fit_{n}_{h}_1_3.json").read_text())


def candidate(z, w, v, n, h, d, tag):
    assert tag == "Single"
    return apply(n, z, w, v, d, get_laws(n, h)[0])
