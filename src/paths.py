"""Every file location in the project, relative to the repository root, so the
code runs unchanged on GitHub, in Google Colab or on any local machine."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
TAB = os.path.join(ROOT, 'tables')
for _d in (RES, FIG, TAB):
    os.makedirs(_d, exist_ok=True)

def data(f): return os.path.join(DATA, f)
def res(f): return os.path.join(RES, f)
