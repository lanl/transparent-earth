"""Compute uncached test predictions and render the multipage supplementary table."""
from pathlib import Path
import runpy
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if __name__=='__main__':
    runpy.run_module('plotting.all_modality_scores',run_name='__main__')
