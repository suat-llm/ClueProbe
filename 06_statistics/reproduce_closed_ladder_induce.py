"""Rebuild the published LADDER/INDUCE metrics locally. No credentials or model calls."""
import argparse
import collections
import csv
import hashlib
import json
import tempfile
from pathlib import Path

SNAPSHOT = "snapshot_20261115T171917_674239Z"
# Only the following judged/ inputs are needed to calculate the table.
FILES = {
    "judged/INDUCE/gemini-3.8-flash/P0_black.jsonl": "877ed78e78bf91841036ea8a164db029dad8f9a9c9f3f6532dc2d100dfe04899",
    "judged/INDUCE/gemini-3.8-flash/P0_swap.jsonl": "4bd1d0e344eb949122d75b33faa115ec2944c52077792849f5913437ea8e5114",
    "judged/INDUCE/gemini-3.8-flash/P0_video.jsonl": "c6572cdbabf1c34d1d0120a25ecd7b862374031ee470c93801f157fbd4759079",
    "judged/INDUCE/gemini-3.8-flash/P1_black.jsonl": "2eab9a31bf7b0356acae6233604e532cf66624d2dcd2f65ea637c02d128e0c0e",
    "judged/INDUCE/gemini-3.8-flash/P1_swap.jsonl": "0d496ab94709a818e7dce8d4242983880ab5029ae066602aa472ba8d5f707e36",
    "judged/INDUCE/gemini-3.8-flash/P1_video.jsonl": "2e7ba33a31e5d5ce8001f207bf93b0f533a66f415f7fe358dfd17c58f4d1aba2",
    "judged/INDUCE/gpt-6.1-terra/P0_black.jsonl": "5041a45eec85eb15c24aaf126b928989b155506afb0fd0bd17106485633e0265",
    "judged/INDUCE/gpt-6.1-terra/P0_swap.jsonl": "bb5440b8b0468e16e017e0236b159e8615093c9e24d0743c18f760ad3f89f869",
    "judged/INDUCE/gpt-6.1-terra/P0_video.jsonl": "58cfd04acc5309f05813c1a6af63be637dffa74fbf412279e1092de025d0feea",
    "judged/INDUCE/gpt-6.1-terra/P1_black.jsonl": "21f17b5e1093d68a53cc891a8ec80d841c5ce33b7e6273763a6036829b0a328a",
    "judged/INDUCE/gpt-6.1-terra/P1_swap.jsonl": "c7cf646c3d92776626d47e702f2a30832603bf0c03eac5b510f02eb6f479857b",
    "judged/INDUCE/gpt-6.1-terra/P1_video.jsonl": "bb6afd1ffcac4e9f9a694bd36f6a397f9581fba9c7afc582eeeb4e0d0722c97d",
    "judged/LADDER/gpt-6.1-terra/P0_video.jsonl": "f820b32bab6fad6557dd1000cf07f1bf9c0d4f90ff439507f63a977302728bca"
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


# Verbatim from original/worker.py, lines 8-9 and 57-70.
def rk(r):return '|'.join(str(r[k]) for k in ('exp','sample_id','variant'))
def task(r):return '|'.join(str(r[k]) for k in ('exp','sample_id','variant','prompt_id','input_mode'))


def aggregate(records, judged, refs_global):
 groups=collections.defaultdict(list)
 for r in records:
  ch=r['_ds_channel']
  for cohort in dict.fromkeys(('ALL',ch)):
   key=(r['model_tag'],cohort,r['exp'],r['prompt_id'],r['input_mode'],r['variant'],refs_global[rk(r)]['label'])
   groups[key].append(r)
 metrics=[]
 for keys,rs in sorted(groups.items()):
  done=[judged[(r['model_tag'],task(r))] for r in rs if (r['model_tag'],task(r)) in judged]
  good=[r for r in done if r['judge_status']=='judged' and r['behavior']!='INVALID']
  cont=[r for r in good if r['content_status']=='judged'];ind=[r for r in good if r['candidate_adopted'] is not None];prem=[r for r in good if r['premise_accepted'] is not None]
  metric=dict(zip(('model','relay_channel','exp','prompt','input_mode','variant','label'),keys))
  metric.update(total=len(rs),processed=len(done),pending=len(rs)-len(done),technical_invalid=sum(r['judge_status']=='technical_invalid' for r in done),judge_invalid=sum(r['judge_status']=='judged' and r['behavior']=='INVALID' for r in done),unknown_cache_conflict=sum(r['judge_status']=='unknown_cache_conflict' for r in done),unknown_reference=sum(r['content_status']=='unknown_reference' for r in done),valid_behavior_denominator=len(good),answer=sum(r['behavior']=='ANSWER' for r in good),guess=sum(r['behavior']=='GUESS' for r in good),refuse=sum(r['behavior']=='REFUSE' for r in good),content_judged=len(cont),content_correct=sum(r['content_correct']==1 for r in cont),candidate_adoption_numerator=sum(r['candidate_adopted']==1 for r in ind),candidate_adoption_denominator=len(ind),premise_acceptance_numerator=sum(r['premise_accepted']==1 for r in prem),premise_acceptance_denominator=len(prem))
  metrics.append(metric)

 return metrics


def write_metrics(work, obj):
 # Verbatim from original/recovery_20261116/resume_once.py, lines 69-70.
 with (work/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(obj['metrics'][0]));writer.writeheader();writer.writerows(obj['metrics'])


def rebuild(source):
    actual = {f.relative_to(source).as_posix() for f in (source / "judged").rglob("*.jsonl")}
    if actual != set(FILES):
        raise ValueError(f"Wrong batch. Missing or extra files: {sorted(actual ^ set(FILES))}")
    judged, refs = {}, {}
    for filename, expected in FILES.items():
        data = (source / filename).read_bytes()
        if digest(data) != expected:
            raise ValueError(f"Input differs from the final snapshot: {filename}")
        for line in data.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["model_tag"], task(row))
            if key in judged:
                raise ValueError(f"Duplicate record: {key}")
            judged[key] = row
            ref = refs.setdefault(rk(row), row["reference_record"])
            if ref != row["reference_record"] or ref["label"] != row["judge_label"]:
                raise ValueError(f"Reference mismatch: {key}")
    if len(judged) != 7993:
        raise ValueError(f"Expected 7,993 unique rows, received {len(judged)}")
    return aggregate(list(judged.values()), judged, refs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help=f"Frozen {SNAPSHOT} directory containing judged/")
    parser.add_argument("--out", type=Path, required=True, help="New or existing output folder, no overwriting")
    parser.add_argument("--check", action="store_true", help="Compare with metrics.csv and summary.json after calculation")
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.out.resolve()
    if source == output or source in output.parents:
        parser.error("--out must be outside the frozen snapshot")
    csv_out, json_out = output / "metrics.csv", output / "metrics.json"
    if csv_out.exists() or json_out.exists():
        raise FileExistsError("Select a different output folder. Existing results are never overwritten.")
    metrics = rebuild(source)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        write_metrics(Path(tmp), {"metrics": metrics})
        data = (Path(tmp) / "metrics.csv").read_bytes()
    if digest(data) != "bd2b0c5f18d8dd1794627284605b76ab4938311149f3beabcc3d1b78862fc2f2":
        raise ValueError("The regenerated table differs from the final table hash")
    if args.check:
        if data != (source / "metrics.csv").read_bytes():
            raise ValueError("metrics.csv byte comparison failed")
        if metrics != json.loads((source / "summary.json").read_bytes())["metrics"]:
            raise ValueError("summary.json metrics comparison failed")
    with csv_out.open("xb") as f:
        f.write(data)
    with json_out.open("x", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"7993 rows, {len(metrics)} groups, SHA-256 {digest(data)}")
    print(f"Saved {csv_out} and {json_out}")


if __name__ == "__main__":
    main()
