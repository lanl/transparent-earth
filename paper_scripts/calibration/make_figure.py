"""Compute missing calibration results, then render the stable paper figure."""
from pathlib import Path
import runpy
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if __name__ == '__main__':
    runpy.run_module('plotting.calibration_figure', run_name='__main__')
