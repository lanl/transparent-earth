"""Build the stress paper figure, reusing validated inference caches."""
from pathlib import Path
import runpy
import sys
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
if __name__ == '__main__':
    runpy.run_path(str(root/'plotting/stress_figure.py'), run_name='__main__')
