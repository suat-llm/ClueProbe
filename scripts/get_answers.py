"""Dispatch verified inference entry points without importing model runtimes."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ENTRIES={
 'j-supplemental':'03_training/supplemental/launch.py',
 'mixed-p0p1':'03_training/mixed/launch.py',
 'train-teacher608':'03_training/train_teacher608.py',
 'llava-repaired':'02_ladder_induce/llava_repaired/run_llava.py',
 'thinking-induce':'02_ladder_induce/thinking/run_thinking.py',
 'intern-supplemental':'04_supplementary/intern/run_intern.py',
 'qwen-main-text':'01_main_text/qwen/run_qwen.py',
 'qwen2b':'02_ladder_induce/open_models/run_qwen2b.py',
 'qwen8b-native':'02_ladder_induce/open_models/run_native_qwen.py',
 'videollama3':'02_ladder_induce/open_models/run_videollama3.py',
 'closed-official':'02_ladder_induce/closed_api/run_official.py',
 'trained-evaluation':'03_training/evaluate.py',
}
def main():
 p=argparse.ArgumentParser(description=__doc__,add_help=('--runner' not in sys.argv));p.add_argument('--runner',required=True,choices=ENTRIES)
 a,rest=p.parse_known_args();raise SystemExit(subprocess.call([sys.executable,str(ROOT/ENTRIES[a.runner]),*rest]))
if __name__=='__main__':main()
