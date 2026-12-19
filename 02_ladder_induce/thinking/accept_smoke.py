"""Accept only complete, valid Thinking smoke records under the exact current protocol."""
import argparse,json
from pathlib import Path
import run_thinking as run

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--root',type=Path,required=True);p.add_argument('--model-path',type=Path,required=True)
 a=p.parse_args();run.ROOT=a.root.resolve();run.WEIGHTS=a.model_path.resolve()
 protocol=run.protocol();frozen=json.loads((run.ROOT/'protocol.json').read_text())
 run.require(protocol==frozen,'Current source, input, checkpoint or environment differs from smoke protocol')
 eos=json.loads((run.WEIGHTS/'generation_config.json').read_text())['eos_token_id'];eos=set(eos if isinstance(eos,list) else [eos])
 jobs=run.selected('smoke');done,counts=run.read_existing('smoke',jobs,run.protocol_hash(protocol),eos)
 run.require(len(done)==len(jobs) and all(r['response_status']=='valid' and r['final_answer'].strip() for r in done.values()),'Smoke incomplete or invalid')
 run.require(len(jobs)==50,'Canonical smoke conditions changed')
 run.core.atomic_json(run.ROOT/'smoke_acceptance.json',{'passed':True,'count':len(done),'protocol_sha256':run.protocol_hash(protocol),'technical_checks_only':True,'counts':dict(counts)})
 print('Thinking smoke technical gate accepted; this is not semantic accuracy validation.')
if __name__=='__main__':main()
