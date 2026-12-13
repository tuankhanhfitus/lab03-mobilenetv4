"""Post-hoc sensitivity analysis; never rewrites original experiment artifacts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from verify_resolution_results import verify


def analyze(root, variant):
    cfg = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    if cfg.get('status') != 'complete' or cfg.get('smoke'):
        raise ValueError(f'Not a completed full experiment: {root}')
    if cfg['max_drop_pp'] != 2 or cfg['min_latency_gain_pct'] != 20:
        raise ValueError('Original experiment must use 2 pp / 20% rule')
    # Validate raw predictions and timing before relying on the saved metrics.
    validation = verify(root)
    with (root / 'metrics.csv').open(newline='', encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r.get('variant', 'resize') == variant]
    vals = [r for r in rows if r['split'] == 'val']
    by_size = {int(r['size']): r for r in vals}
    if len(by_size) != len(vals) or set(by_size) != set(cfg['sizes']):
        raise ValueError('Missing or duplicate validation rows')
    control = by_size[224]
    candidates = []
    for size, r in sorted(by_size.items(), reverse=True):
        if size == 224:
            continue
        loss = float(control['accuracy_pct']) - float(r['accuracy_pct'])
        latency = float(r['latency_ms'])
        gain = 100 * (1 - latency / float(control['latency_ms']))
        if not all(map(math.isfinite, (loss, latency, gain))) or latency <= 0:
            raise ValueError('Invalid metrics')
        candidates.append(dict(size=size, validation_drop_pp=loss, latency_gain_pct=gain,
                               latency_ms=latency, passes_20=loss <= 2 and gain >= 20,
                               passes_15=loss <= 2 and gain >= 15))
    def select(key):
        return min((c for c in candidates if c[key]), key=lambda c: c['latency_ms'],
                   default={'size': 224})['size']
    original = select('passes_20')
    if original != cfg['selected_size']:
        raise ValueError('Original selection does not match saved configuration')
    return dict(variant=variant, original_selected_size=original,
                exploratory_selected_size=select('passes_15'), candidates=candidates,
                verified_metric_rows=validation['metric_rows'],
                source_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                               for name in ('config.json', 'metrics.csv', 'predictions.csv', 'timings.csv')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resize', type=Path, default=Path('results/resolution/seed42-cpu'))
    parser.add_argument('--finetune', type=Path, default=Path('results/low-resolution/seed42-cpu'))
    parser.add_argument('--output', type=Path, help='Optional separate JSON output (must not exist)')
    args = parser.parse_args()
    result = dict(status='PASS', analysis_type='post_hoc_sensitivity',
                  original_latency_threshold_pct=20, exploratory_latency_threshold_pct=15,
                  maximum_validation_drop_pp=2,
                  scope='Threshold 15% considered after results were known; no independent confirmation. Selection calculations use validation accuracy and measured forward latency, not test accuracy. Original artifacts unchanged.',
                  resize=analyze(args.resize, 'resize'), finetune=analyze(args.finetune, 'finetune'))
    payload = json.dumps(result, indent=2, ensure_ascii=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as f:
            f.write(payload)
    print(payload, end='')


if __name__ == '__main__':
    main()
