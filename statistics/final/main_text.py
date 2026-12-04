"""Pure analysis extracted from the final merged MAIN/TEXT report.

Source identity and portability changes: metadata/final_statistics_ports.json.
No historical publisher or production worker is imported.
"""
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
POST = HERE.parent
PROJECT = POST.parent
BASE = PROJECT.parent
HIST = BASE / 'video_ooc_judged_20261031'
OLD = BASE / 'video_ooc_v11_analysis_20261031/results'
AUDIT = BASE / 'video_ooc_main_judge_audit_20261103'
REF_SHA = 'ce7b5ad90ebe646a0fb67ed83420bd59e27c7aa24358a4f835db653112fccd1b'
META_SHA = 'afd0b63511acf53d13a7321a68dddd09ffc4c2fe22dfdd19f38f6087634eaa87'
HIST_FILES_SHA = 'c89d2579c712339d92d782f8b30be7540617187767de4649caede54de2ea6bee'
GROUPS = (('MAIN', 'P0', 'video'), ('MAIN', 'P1', 'video'), ('TEXT', 'P0', 'none'))
METRICS = {'A': 'A_acc', 'G': 'G_appr', 'U': 'U_refusal'}

def require(test, message):
    if not test:
        raise ValueError(message)

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda : f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def pack(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

def jl(p):
    with p.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def get(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def key(r):
    return (r['exp'], r['model_tag'], r['prompt_id'], r['sample_id'])

def strict(r):
    label = r['label']
    b = r['behavior']
    if b == 'INVALID':
        return None
    if label == 'U':
        return int(b == 'REFUSE')
    if b != ('ANSWER' if label == 'A' else 'GUESS'):
        return 0
    return r['content_correct']

def technical_invalid(r):
    return r['inference_status'] != 'ok' or not r['final_answer'].strip() or str(r.get('response_status', '')).startswith('invalid')

def quality(rows, new_models):
    """Archive completeness never establishes output quality."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[r['model_tag'], r['exp'], r['prompt_id']].append(r)
    out = []
    for ((model, exp, prompt), rs) in sorted(buckets.items()):
        raw = len(rs)
        tech = sum((technical_invalid(r) for r in rs))
        invalid = sum((technical_invalid(r) or r['behavior'] == 'INVALID' for r in rs))
        stop_unknown = sum((r.get('finish_reason_status') == 'not_verified' or not r.get('finish_reason') for r in rs))
        gate = 'fail' if invalid * 20 >= raw else 'unverified' if stop_unknown else 'pass'
        out.append(dict(model=model, exp=exp, prompt=prompt, raw=raw, technical_invalid=tech, invalid=invalid, invalid_rate=invalid / raw, length_truncated=sum((r.get('finish_reason') == 'length' for r in rs)), termination_unverified=stop_unknown, quality_gate=gate, threshold_exclusive=0.05, inference_complete=True, scoring_complete=True, scored_rows=raw, coverage_1721=raw == 1721, archive_scope='new_complete_1721' if model in new_models else 'historical_frozen_available', quality_note={'fail': '未达 v11 门槛（无效/报错须 <5%）；禁止仅凭有效子集判断模型优劣。', 'unverified': '已记录无效/报错低于5%，但历史终止信息未全核实，不能宣称完整质量通过。', 'pass': '已记录无效/报错 <5%；此状态不代表回答正确率高。'}[gate]))
    return out

def indexes():
    refpath = HIST / 'reference_annotations.jsonl'
    qp = OLD / '逐题结果_最终细分类_20261101.csv'
    require(sha(refpath) == REF_SHA and sha(qp) == META_SHA, 'Changed master or audited final type/qualifier source')
    refs = {r['sample_id']: r for r in jl(refpath)}
    meta = {}
    with qp.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            ref = refs[r['sample_id']]
            fine = ref['label'] + ('+' + (ref['evidence_axis'] or '未记录') if ref['label'] != 'A' else '') + ('+CL' if ref['scope'] == 'CL' else '')
            require(r['question_type'] == fine and r['question'] == ref['question'] and (r['video_id'] == ref['video_id']), 'Metadata join mismatch')
            m = dict(fine=fine, qualifier=int(r['qualifier_estimate']) if r['qualifier_estimate'] else None, kind=r['semantic_question_kind_auto'])
            require(meta.setdefault(r['sample_id'], m) == m, 'Unstable question metadata')
    require(len(meta) == len(refs) == 1721, 'Expected 1721 questions')
    return (refs, meta)

def validate_record(r, ref):
    require(r['question'] == ref['question'] and r['judge_model'] == 'deepseek-flash' and (not r.get('judge_error')), 'Invalid question or judge identity')
    require(r['judge_prompt_version'] == 'v11-A3-A4-unmodified' and r['behavior'] in ('ANSWER', 'GUESS', 'REFUSE', 'INVALID'), 'Mixed rubric or invalid behavior')
    require((r['exp'], r['prompt_id'], r['input_mode']) in GROUPS and r['variant'] == 'orig', 'Unsupported input mode')
    require(isinstance(r['final_answer'], str) and math.isfinite(r['latency_s']) and (r['latency_s'] > 0), 'Invalid answer/time')
    require(r['content_correct'] is None or (type(r['content_correct']) is int and r['content_correct'] in (0, 1)), 'Invalid content code')
    if technical_invalid(r):
        require(r['behavior'] == 'INVALID', 'Technical INVALID was discarded')
    if r['content_correct'] is not None:
        require(ref['label'] in ('A', 'G') and r['behavior'] in ('ANSWER', 'GUESS') and (ref['reference_status'] == 'ok'), 'Unjustified content judgment')

def load_new(m, refs, history_models):
    require(m not in history_models and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*', m), 'Model overlaps history, or name is not a path-safe tag')
    folder = POST / 'new_judge_run/models' / m
    state = get(folder / 'status.json')
    ready = POST / 'ready' / m
    manifest = get(ready / 'input_manifest.json')
    require(state['state'] == 'complete' and state['completed_rows'] == 5163, 'Waiting for complete scoring: ' + m)
    require(manifest['status'] == 'accepted_unscored' and manifest['rows'] == 5163 and (manifest['reference_sha256'] == REF_SHA) and (manifest['model_profile']['model_tag'] == m), 'Incomplete source acceptance')
    require(state['input_sha256'] == manifest['input_sha256'] == sha(ready / 'inputs.jsonl') and sha(ready / 'reference_annotations.jsonl') == REF_SHA, 'Input fingerprint mismatch')
    protocol = get(folder / 'protocol_snapshot.json')
    require(protocol['protocol'] == state['protocol'] and protocol['run_signature'] == state['run_signature'] and (protocol['input_sha256'] == manifest['input_sha256']) and (protocol['prompt_sha256'] == manifest['prompt_sha256'] == '32dff4d0d93f14c5ac798cab4a76e035a8813bdc9f81d6652c43d75d6aeaf9df') and (protocol['qualified_prompt_version'] == 'v11-A3-A4-unmodified') and (protocol['provider']['model'] == 'deepseek-flash') and (protocol['provider']['endpoint'] == 'https://api.deepseek.com/chat/completions'), 'Mismatched judge protocol')
    original = {r['id']: r for r in jl(ready / 'inputs.jsonl')}
    eligible = {f'judged/{e}/{m}/{p}_{mde}.jsonl' for (e, p, mde) in GROUPS}
    require(set(state['files']) == eligible, 'Unexpected judged file set')
    rows = []
    for (name, check) in state['files'].items():
        path = folder / name
        require(sha(path) == check, 'Changed judged file ' + name)
        (e, prompt) = (name.split('/')[1], path.name.split('_')[0])
        group = list(jl(path))
        require(len(group) == 1721 and {r['sample_id'] for r in group} == set(refs), 'Incomplete group')
        for r in group:
            require(r['model_tag'] == m and r['exp'] == e and (r['prompt_id'] == prompt) and (r['judge_run_signature'] == state['run_signature']), 'Wrong group or signature')
            src = original.pop(r['id'])
            require(all((r[k] == v for (k, v) in src.items())), 'Judge overwrote inference output')
            validate_record(r, refs[r['sample_id']])
        rows += group
    require(not original and len({key(r) for r in rows}) == 5163, 'New records omitted or duplicated')
    config = {'profile': manifest['model_profile'], 'groups': manifest['groups'], 'judge_run_signature': state['run_signature'], 'judge_prompt_version': protocol['qualified_prompt_version'], 'returned_judge_model': 'deepseek-flash'}
    return (rows, config, {'state_sha': sha(folder / 'status.json'), 'input_sha': manifest['input_sha256'], 'files': state['files']})

def summarize(items):
    vals = [strict(r) for r in items if r['behavior'] != 'INVALID']
    times = [r['latency_s'] for r in items]
    n = len(vals)
    raw = len(items)
    invalid = raw - n
    k = vals.count(1)
    unknown = vals.count(None)
    return dict(raw=raw, valid=n, invalid=invalid, k=k, unknown=unknown, technical_invalid=sum((technical_invalid(r) for r in items)), full_lower=k / raw, full_upper=(k + unknown) / raw, mean_seconds=sum(times) / len(times), median_seconds=statistics.median(times))

def aggregate(rows, sets):
    out = []
    for (view, ids) in sets.items():
        buckets = defaultdict(list)
        for r in rows:
            if r['sample_id'] in ids:
                buckets[r['model_tag'], r['exp'], r['prompt_id'], r['label']].append(r)
        for ((m, e, p, l), rs) in sorted(buckets.items()):
            out.append(dict(view=view, model=m, exp=e, prompt=p, label=l, **summarize(rs)))
    return out

def verify_history(summary):
    names = {'full': '主集可用全量', 'common': '六模型共同1720', 'clean': '敏感性1716'}
    with (OLD / 'T1_统一指标与Wilson区间.csv').open(encoding='utf-8-sig', newline='') as f:
        old = {(r['view'], r['model'], r['exp'], r['prompt']): r for r in csv.DictReader(f)}
    for s in summary:
        h = old[names[s['view']], s['model'], s['exp'], s['prompt']]
        metric = METRICS[s['label']]
        require(tuple((int(h[metric + '_' + k]) for k in ['n', 'k', 'unknown'])) == (s['valid'], s['k'], s['unknown']), 'Historical denominator regression')
    require(len(summary) == 162, 'Missing historical strict metric cell')

def paired(rows, sets):
    import numpy as np
    main = defaultdict(lambda : defaultdict(dict))
    for r in rows:
        if r['exp'] == 'MAIN':
            main[r['model_tag']][r['sample_id']][r['prompt_id']] = r
    out = []
    for (view, allowed) in sets.items():
        for (model, by_id) in sorted(main.items()):
            g = defaultdict(lambda : defaultdict(list))
            for sid in sorted(allowed & by_id.keys()):
                both = by_id[sid]
                if not {'P0', 'P1'} <= both.keys():
                    continue
                r = both['P0']
                (x, y) = (strict(r), strict(both['P1']))
                if x is None or y is None:
                    continue
                for src in ('全部', r['video_source']):
                    g[src, r['label']][r['video_source'], r['video_id']].append((x, y))
            for ((source, label), clips) in sorted(g.items()):
                a = np.array([[len(p), sum((x for (x, y) in p)), sum((y for (x, y) in p))] for c in sorted(clips) for p in [clips[c]]])
                (ns, k0, k1) = map(int, a.sum(axis=0))
                pick = np.random.default_rng(20261031).integers(0, len(a), (1000, len(a)))
                tot = a[pick].sum(axis=1)
                (lo, hi) = np.quantile((tot[:, 2] - tot[:, 1]) / tot[:, 0], [0.025, 0.975])
                flattened = [xy for pairs in clips.values() for xy in pairs]
                gain = sum((y > x for (x, y) in flattened))
                loss = sum((y < x for (x, y) in flattened))
                chi = (gain - loss) ** 2 / (gain + loss) if gain + loss else 0
                out.append(dict(view=view, model=model, source=source, label=label, paired_n=ns, videos=len(clips), P0_k=k0, P1_k=k1, delta=(k1 - k0) / ns, CI_low=float(lo), CI_high=float(hi), gain=gain, loss=loss, mcnemar_chi2=chi, p_unadjusted=math.erfc(math.sqrt(chi / 2))))
    return out

def rows_and_receipt(models):
    (refs, meta) = indexes()
    hp = HIST / 'judged'
    paths = sorted(hp.rglob('*.jsonl'))
    fingerprints = {p.relative_to(hp).as_posix(): sha(p) for p in paths}
    require(hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest() == HIST_FILES_SHA, 'Historical judgment files changed')
    rows = [r for p in paths for r in jl(p)]
    hm = {r['model_tag'] for r in rows}
    require(len(rows) == 30972 and len(hm) == 6 and (len({key(r) for r in rows}) == 30972), 'Expected six unique frozen model groups')
    for r in rows:
        validate_record(r, refs[r['sample_id']])
    audit_config = AUDIT / 'raw_trace.json'
    config = dict(get(audit_config)['settings_recovered_from_configs'])
    receipts = {'historical_judged_files': fingerprints, 'historical_config_sha': sha(audit_config), 'reference_sha': REF_SHA, 'metadata_sha': META_SHA, 'new': {}}
    for m in models:
        (extra, config[m], receipts['new'][m]) = load_new(m, refs, hm)
        rows += extra
    for r in rows:
        ref = refs[r['sample_id']]
        require(all((k not in r or r[k] == ref[k] for k in ('video_source', 'video_id', 'label'))), 'Reference fields conflict with source record')
        r.update({k: ref[k] for k in ('video_source', 'video_id', 'label')})
    maps = defaultdict(set)
    for r in rows:
        if r['exp'] == 'MAIN':
            maps[r['model_tag'], r['prompt_id']].add(r['sample_id'])
    common = set.intersection(*maps.values())
    disputed = {sid for (sid, ref) in refs.items() if ref['historically_disputed']}
    sets = {'full': set(refs), 'common': common, 'clean': common - disputed}
    require([len(v) for v in sets.values()] == [1721, 1720, 1716], 'Question coverage changed; review before release')
    summary = aggregate(rows, sets)
    verify_history([s for s in summary if s['model'] in hm])
    return (refs, meta, rows, config, receipts, sets, summary)
