"""One entry point for the whole project.

  python src/run_all.py            quick mode, about 1 minute. Rebuilds every
                                   table and figure of the manuscript from the
                                   saved out-of-sample forecasts in results/.
  python src/run_all.py --full     full mode. Re-estimates every model from the
                                   raw data first (about 1.5 to 2 hours on 2 CPU
                                   cores), then rebuilds the tables and figures.
"""
import sys, os, subprocess, time
SRC = os.path.dirname(os.path.abspath(__file__))

def step(script, label):
    t = time.time(); print(f'\n>>> {label}  ({script})', flush=True)
    subprocess.run([sys.executable, os.path.join(SRC, script)], check=True)
    print(f'    finished in {time.time() - t:.0f}s', flush=True)

if __name__ == '__main__':
    step('tests.py', 'Self-checks of the engine, timing rule and portfolio code')
    if '--full' in sys.argv:
        step('run_t1.py', 'Table 1: yields-only models, US')
        step('run_t2.py', 'Table 2: macro models, US, euro AAA, euro all ratings, credit spread, leaked US')
        step('run_restricted.py', 'Slope-only and Fama-Bliss regressions, all curves')
        step('run_spreads.py', 'Diagnostic: stationary inputs for the Table 1 models')
        step('run_lag.py', 'Diagnostic: macro data lagged one month')
    step('run_econ.py', 'Economic value, subperiods and business cycle')
    if os.environ.get('SMOKE') == '1':
        print('\nSmoke run complete: every estimation step executed. Figures and tables need the '
              'full model set, so they are skipped. Restore results/ from the repository before quick mode.')
        sys.exit(0)
    step('make_figs.py', 'Figures')
    step('make_tables.py', 'Tables')
    print('\nDone. Outputs are in figures/ and tables/.')
