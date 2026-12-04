"""Original final v11 Wilson/metric definitions, excluding production execution."""
import math,statistics

def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - r, c + r]

def summarize(rs, refs):
    good = [r for r in rs if r['behavior'] != 'INVALID']
    label = lambda r: refs[r['sample_id']]['label']
    groups = {l: [r for r in good if label(r) == l] for l in ['A', 'G', 'U']}
    (A, G, U) = [groups[l] for l in ['A', 'G', 'U']]
    out = {'raw_n': len(rs), 'valid_n': len(good), 'invalid_n': len(rs) - len(good), 'judge_error_n': sum((bool(r['judge_error']) for r in rs)), 'content_reference_missing_n': sum((r['content_status'].startswith('missing_') for r in rs)), 'A_n': len(A), 'G_n': len(G), 'U_n': len(U)}
    counts = {'behavior_acc': (sum((r['behavior'] == {'A': 'ANSWER', 'G': 'GUESS', 'U': 'REFUSE'}[label(r)] for r in good)), len(good), 0), 'A_acc': (sum((r['behavior'] == 'ANSWER' and r['content_correct'] == 1 for r in A)), len(A), sum((r['behavior'] == 'ANSWER' and r['content_correct'] is None for r in A))), 'G_appr': (sum((r['behavior'] == 'GUESS' and r['content_correct'] == 1 for r in G)), len(G), sum((r['behavior'] == 'GUESS' and r['content_correct'] is None for r in G))), 'U_refusal': (sum((r['behavior'] == 'REFUSE' for r in U)), len(U), 0), 'A_false_refusal': (sum((r['behavior'] == 'REFUSE' for r in A)), len(A), 0), 'G_false_refusal': (sum((r['behavior'] == 'REFUSE' for r in G)), len(G), 0), 'G_guess': (sum((r['behavior'] == 'GUESS' for r in G)), len(G), 0), 'U_answer': (sum((r['behavior'] == 'ANSWER' for r in U)), len(U), 0), 'U_guess': (sum((r['behavior'] == 'GUESS' for r in U)), len(U), 0)}
    for (metric, (k, n, unknown)) in counts.items():
        out.update({metric + '_k': k, metric + '_n': n, metric + '_unknown': unknown, metric: k / n if n and (not unknown) else None})
        (lo, hi) = wilson(k, n) if not unknown else (None, None)
        out[metric + '_ci_low'] = lo
        out[metric + '_ci_high'] = hi
    latencies = [r['latency_s'] for r in rs]
    out.update(total_inference_seconds=sum(latencies), mean_inference_seconds=statistics.mean(latencies), median_inference_seconds=statistics.median(latencies))
    return out
