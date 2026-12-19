"""Offline coverage audits and frozen statistics reproduction."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__,add_help=('--workflow' not in sys.argv))
 p.add_argument('--workflow',choices=['coverage','y2y3','paired','star','y4-coverage','final','closed-ladder-induce'],default='coverage')
 a,rest=p.parse_known_args()
 target={'coverage':'tools/audit_results.py','y2y3':'06_statistics/reproduce_y2y3.py','paired':'06_statistics/reproduce_paired.py','star':'06_statistics/reproduce_star.py','y4-coverage':'06_statistics/reproduce_y4_coverage.py','final':'06_statistics/reproduce_final.py','closed-ladder-induce':'06_statistics/reproduce_closed_ladder_induce.py'}[a.workflow]
 raise SystemExit(subprocess.call([sys.executable,str(ROOT/target),*rest]))
if __name__=='__main__':main()
