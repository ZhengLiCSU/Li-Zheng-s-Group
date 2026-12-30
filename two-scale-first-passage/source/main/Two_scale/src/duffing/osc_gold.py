"""Blind reference inventory. Solves all validation points for scoring only."""
from osc_screen import *
def path(key,j):return W/key.replace('_lf','_hf')/f'group{j:04d}.npz'
