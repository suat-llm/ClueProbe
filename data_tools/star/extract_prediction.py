"""Extract only input/answer fields from the frozen official STAR validation source."""
import argparse,hashlib,json
from pathlib import Path
EXPECTED_SHA='c88335ce19281d882cb9b47f8126296cddee864f4ad0cf99bebc9c0a8533097c'
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
 raw=a.root.resolve()/'raw';source=raw/'STAR_val.json';b=source.read_bytes()
 if hashlib.sha256(b).hexdigest()!=EXPECTED_SHA:raise ValueError('Official source changed; review version before extraction')
 selected=[]
 for row in json.loads(b):
  if not row['question_id'].startswith('Prediction'):continue
  r={k:row[k] for k in ('question_id','question','video_id','start','end','answer')}
  r['choices']=[{k:c[k] for k in ('choice_id','choice')} for c in row['choices']];selected.append(r)
 if len(selected)!=624:raise ValueError('Frozen Prediction population changed')
 out=raw/'prediction_val_compact.json'
 if out.exists():raise FileExistsError('Preserve existing compact input; use another run root')
 out.write_text(json.dumps(selected,ensure_ascii=False),encoding='utf-8')
 print('Extracted frozen Prediction population; no sampling or inference performed.')
if __name__=='__main__':main()
