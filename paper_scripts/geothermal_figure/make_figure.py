"""Entry point for cached inference and plotting; see README.md beside this file."""
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))

if __name__ == '__main__':
    # plotting.__init__ exports GPU inference classes eagerly. Execute the
    # standalone module directly so plot-only runs do not import those classes.
    runpy.run_path(str(root / 'plotting/geothermal_figure.py'), run_name='__main__')
