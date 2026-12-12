"""M3: compare input resolutions using a fixed paired-run Pet baseline checkpoint."""
import argparse
import csv
import hashlib
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image

SIZES = (224, 192, 160, 128)
CLASSES = 37
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MODEL = 'mobilenetv4_conv_small.e2400_r224_in1k'


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _hash(f)


def _hash(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def read_split(path, image_col=None, label_col=None, split_col=None):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        def col(explicit, aliases):
            match = explicit or next((x for x in aliases if x in fields), None)
            if match not in fields:
                raise ValueError(f'Cannot identify column {aliases}; CSV fields={fields}. Use --image-col, --label-col, --split-col.')
            return match
        ic = col(image_col, ('image', 'filename', 'file_name', 'path', 'image_path', 'image_name', 'sample', 'file'))
        lc = col(label_col, ('target', 'label', 'class_idx', 'class_index', 'class_id', 'label_idx', 'target_idx', 'label_id', 'y_true'))
        sc = col(split_col, ('split', 'partition', 'subset', 'set'))
        groups = {'train': [], 'val': [], 'test': []}
        seen = set()
        for row in reader:
            split = row[sc].strip().lower()
            if split in ('validation', 'valid'): split = 'val'
            if split not in groups: raise ValueError(f'Unknown split: {split}')
            name = Path(row[ic].strip().replace('\\', '/')).name
            if not name or name in ('.', '..'): raise ValueError('Invalid image name')
            if not Path(name).suffix: name += '.jpg'
            label = int(row[lc])
            if not 0 <= label < CLASSES: raise ValueError(f'Expected zero-based labels 0..36: {name}, {label}')
            if name in seen: raise ValueError(f'Duplicate image across split: {name}')
            seen.add(name)
            groups[split].append((name, label))
    return groups


def locate_images(root):
    root = Path(root)
    for folder in (root / 'oxford-iiit-pet' / 'images', root / 'images', root):
        if folder.is_dir() and any(folder.glob('*.jpg')):
            return folder
    raise FileNotFoundError(f'No Pet JPG images under {root}; pass --data to images or dataset root.')


def verify_split(groups, images):
    expected = {'train': 2944, 'val': 736, 'test': 3669}
    for split, n in expected.items():
        rows = groups[split]
        if len(rows) != n or set(y for _, y in rows) != set(range(CLASSES)):
            raise ValueError(f'Unexpected {split} size/classes: {len(rows)} (expected {n}, 37 classes)')
    # Check official identities when annotations are available, and label consistency by breed.
    breed_to_label = {}
    for rows in groups.values():
        for name, label in rows:
            if not (images / name).is_file(): raise FileNotFoundError(images / name)
            breed = Path(name).stem.rsplit('_', 1)[0].lower()
            if breed in breed_to_label and breed_to_label[breed] != label:
                raise ValueError(f'Inconsistent class for {breed}')
            breed_to_label[breed] = label
    if len(breed_to_label) != CLASSES or len(set(breed_to_label.values())) != CLASSES:
        raise ValueError('Breed/label mapping is not one-to-one.')
    annotations = images.parent / 'annotations'
    checked = False
    if (annotations / 'test.txt').exists() and (annotations / 'trainval.txt').exists():
        def names(file):
            return {line.split()[0] + '.jpg' for line in file.read_text().splitlines() if line.strip() and not line.startswith('#')}
        if names(annotations / 'test.txt') != {x for x, _ in groups['test']}:
            raise ValueError('Test identities differ from official annotations.')
        if names(annotations / 'trainval.txt') != {x for k in ('train','val') for x, _ in groups[k]}:
            raise ValueError('Train/val identities differ from official annotations.')
        checked = True
    return breed_to_label, checked


class PetView(Dataset):
    def __init__(self, root, rows, size):
        self.root, self.rows = root, rows
        # Keep crop fraction consistent: 224/256 = .875.
        self.transform = T.Compose([T.Resize(round(size / .875), interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size), T.ToTensor(), T.Normalize(MEAN, STD)])
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        name, label = self.rows[i]
        with Image.open(self.root / name) as image:
            x = self.transform(image.convert('RGB'))
        return x, label, name


def load_model(path):
    import timm
    model = timm.create_model(MODEL, pretrained=False, num_classes=CLASSES)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(payload, dict):
        for key in ('model_state_dict', 'state_dict', 'model_state', 'model', 'weights'):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict) or not all(isinstance(v, torch.Tensor) for v in payload.values()):
        raise ValueError('Unsupported checkpoint format; ask M2 for the 37-class state_dict.')
    for prefix in ('module.', '_orig_mod.'):
        if all(k.startswith(prefix) for k in payload):
            payload = {k[len(prefix):]: v for k, v in payload.items()}
    model.load_state_dict(payload, strict=True)
    return model.cpu().float().eval()


def metrics(confusion):
    n = int(confusion.sum())
    tp = confusion.diag().double()
    denom = confusion.sum(0) + confusion.sum(1)
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), 0.)
    return {'images': n, 'correct': int(tp.sum()), 'accuracy_pct': float(tp.sum()) / n * 100, 'macro_f1_pct': float(f1.mean()) * 100}


@torch.inference_mode()
def evaluate(model, view, batch, size, split, writer):
    conf = torch.zeros(CLASSES, CLASSES, dtype=torch.int64)
    for x, y, names in DataLoader(view, batch_size=batch, shuffle=False, num_workers=0):
        logits = model(x)
        if logits.shape != (len(y), CLASSES): raise ValueError(f'Unexpected logits shape: {logits.shape}')
        pred = logits.argmax(1)
        conf += torch.bincount(y * CLASSES + pred, minlength=CLASSES**2).reshape(CLASSES, CLASSES)
        for name, truth, p in zip(names, y.tolist(), pred.tolist()):
            writer.writerow((split, size, name, truth, p, int(truth == p)))
    return metrics(conf)


@torch.inference_mode()
def complexity(model, sample):
    """Count Conv2d + Linear MACs only; excludes bias/BN/activation/pooling."""
    macs = 0
    handles = []
    def hook(layer, inp, out):
        nonlocal macs
        if isinstance(layer, nn.Conv2d):
            macs += out.numel() * (layer.in_channels // layer.groups) * math.prod(layer.kernel_size)
        else:
            macs += out.numel() * layer.in_features
    try:
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                handles.append(layer.register_forward_hook(hook))
        model(sample)
    finally:
        for h in handles: h.remove()
    return {'parameters': sum(p.numel() for p in model.parameters()), 'conv_linear_macs': macs}


@torch.inference_mode()
def benchmark(model, sample, warmup, repeats):
    for _ in range(warmup): model(sample)
    times = []
    for _ in range(repeats):
        t = time.perf_counter_ns()
        model(sample)
        times.append((time.perf_counter_ns() - t) / 1e6)
    return times


def timing(times):
    mean = statistics.mean(times)
    ordered = sorted(times)
    return {'latency_ms': mean, 'p95_ms': ordered[math.ceil(.95 * len(times)) - 1], 'throughput_img_s': 1000 / mean}


def select(rows, max_drop, min_gain):
    base = next(r for r in rows if r['size'] == 224)
    eligible = [r for r in rows if r['size'] != 224 and base['accuracy_pct'] - r['accuracy_pct'] <= max_drop and 100 * (1-r['latency_ms']/base['latency_ms']) >= min_gain]
    return min(eligible, key=lambda r: (r['latency_ms'], -r['accuracy_pct'], -r['size']))['size'] if eligible else 224


def csv_dump(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def report(out, rows, chosen, status):
    full = status == "complete"
    base = next(r for r in rows if r['split']=='test' and r['size']==224)
    lines = ['# Resolution reduction — Nguyễn Tuấn Khanh', '', 'Status: ' + ('Full evaluation' if full else f'{status.upper()} — not report evidence'), '', f'Validation-selected resolution: **{chosen} × {chosen}**. Test was not used for selection.', '', '| Input | Test Accuracy (%) | Test Macro-F1 (%) | Params | Conv+Linear MACs (M) | Mean latency (ms) | P95 (ms) | Images/s | ΔAcc (pp) | Latency reduction (%) |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['split'] != 'test': continue
        lines.append(f"| {r['size']}² | {r['accuracy_pct']:.2f} | {r['macro_f1_pct']:.2f} | {r['parameters']} | {r['conv_linear_macs']/1e6:.3f} | {r['latency_ms']:.3f} | {r['p95_ms']:.3f} | {r['throughput_img_s']:.2f} | {r['accuracy_pct']-base['accuracy_pct']:+.2f} | {100*(1-r['latency_ms']/base['latency_ms']):+.2f} |")
    lines += ['', 'Latency is CPU FP32 batch-1 forward only, synthetic tensors, no image decode or preprocessing. MACs count Conv2d and Linear only, not all operators. The same checkpoint is used at all resolutions. No claim about mobile latency. See config.json and raw timings. A failed improvement is a valid outcome.']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for split, marker in [('val','o'), ('test','s')]:
            rs = [r for r in rows if r['split']==split]
            ax.scatter([r['latency_ms'] for r in rs], [r['accuracy_pct'] for r in rs], label=split, marker=marker)
            for r in rs:
                ax.annotate(str(r['size']), (r['latency_ms'], r['accuracy_pct']), xytext=(4,4), textcoords='offset points')
        ax.set(xlabel='Mean forward latency (ms; lower is better)', ylabel='Top-1 accuracy (%)', title='Accuracy–latency trade-off' + ('' if full else ' (diagnostic only)'))
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/'accuracy_latency.png', dpi=180); plt.close(fig)
    except ImportError:
        print('matplotlib not installed: chart skipped')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/pet'))
    p.add_argument('--split', type=Path, default=Path('results/random-erasing/seed42/split.csv'))
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--sha256', help='Expected SHA-256 from paired baseline handoff')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=32, help='Accuracy evaluation only; timing always batch 1')
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--max-drop-pp', type=float, default=2.0)
    p.add_argument('--min-latency-gain-pct', type=float, default=20.0)
    p.add_argument('--image-col'); p.add_argument('--label-col'); p.add_argument('--split-col')
    p.add_argument('--smoke', action='store_true', help='2 examples/class/split; reduced timing; NOT report evidence')
    p.add_argument('--allow-reference-mismatch', action='store_true', help='Diagnostic only: results flagged if old paired baseline counts differ')
    a = p.parse_args()
    if min(a.threads, a.batch_size, a.repeats, a.rounds) < 1 or a.warmup < 0 or a.max_drop_pp < 0 or not 0 <= a.min_latency_gain_pct <= 100: p.error('Invalid settings')
    if a.output.exists(): p.error('Output directory already exists; use a new one.')
    if not a.smoke and (a.warmup < 20 or a.repeats < 100 or a.rounds < 3): p.error('Full run requires >=20 warmup, >=100 repeats and >=3 rounds')
    if not a.smoke and not a.sha256: p.error('Full run requires --sha256 from M2 paired baseline handoff')
    checkpoint_hash = sha256(a.checkpoint)
    if a.sha256 and checkpoint_hash.lower() != a.sha256.lower(): p.error('Checkpoint SHA-256 mismatch')
    groups = read_split(a.split, a.image_col, a.label_col, a.split_col)
    images = locate_images(a.data)
    class_map, checked = verify_split(groups, images)
    torch.set_num_threads(a.threads); torch.manual_seed(42)
    model = load_model(a.checkpoint)
    if a.smoke:
        for split in ('val','test'):
            groups[split] = [row for c in range(CLASSES) for row in [x for x in groups[split] if x[1]==c][:2]]
        a.warmup, a.repeats, a.rounds = min(a.warmup, 2), min(a.repeats, 3), 1
    a.output.mkdir(parents=True)
    config = {'status':'running', 'smoke':a.smoke, 'model':MODEL, 'checkpoint_sha256':checkpoint_hash, 'split_sha256':sha256(a.split), 'class_map':class_map, 'official_identities_checked':checked, 'sizes':SIZES, 'crop_pct':.875, 'resize_short_side':{s:round(s/.875) for s in SIZES}, 'mean':MEAN, 'std':STD, 'threads':a.threads, 'quality_batch':a.batch_size, 'timing_batch':1, 'dtype':'float32', 'device':'cpu', 'warmup':a.warmup, 'repeats':a.repeats, 'rounds':a.rounds, 'seed':42, 'max_drop_pp':a.max_drop_pp, 'min_latency_gain_pct':a.min_latency_gain_pct, 'platform':platform.platform(), 'processor':platform.processor(), 'torch':torch.__version__, 'macs_scope':'Conv2d + Linear; 1 MAC per multiply-accumulate; excludes other ops'}
    import timm, torchvision
    config.update(timm=timm.__version__, torchvision=torchvision.__version__)
    def save_config(): (a.output/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    save_config()
    samples = {s:torch.randn(1,3,s,s) for s in SIZES}
    stats = {s:complexity(model, samples[s]) for s in SIZES}
    times = {s:[] for s in SIZES}; raw = []
    rng = random.Random(42)
    for rnd in range(a.rounds):
        order = list(SIZES); rng.shuffle(order)
        for s in order:
            ts = benchmark(model, samples[s], a.warmup, a.repeats)
            times[s].extend(ts)
            raw.extend({'round':rnd+1,'size':s,'iteration':i+1,'latency_ms':t} for i,t in enumerate(ts))
    csv_dump(a.output/'timings.csv',raw)
    for s in SIZES: stats[s].update(timing(times[s]))
    rows = []
    mismatches = []
    with (a.output/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(('split','size','image','target','prediction','correct'))
        for split, expected in [('val',627),('test',2943)]:
            for s in SIZES:
                q = evaluate(model, PetView(images,groups[split],s), a.batch_size,s,split,w)
                row = {'split':split,'size':s,**q,**stats[s]}; rows.append(row)
                print(f"{split} {s}: {q['correct']}/{q['images']} | Acc={q['accuracy_pct']:.2f}% | F1={q['macro_f1_pct']:.2f}% | {stats[s]['latency_ms']:.3f}ms",flush=True)
                if s==224 and not a.smoke and q['correct'] != expected:
                    mismatches.append(f'{split}: expected {expected}, got {q["correct"]}')
                    if not a.allow_reference_mismatch:
                        config.update(status='reference_mismatch',reference_mismatches=mismatches); save_config()
                        raise RuntimeError('224 baseline does not reproduce paired run; check checkpoint, mapping and preprocessing. ' + mismatches[-1])
            if split=='val':
                chosen=select(rows,a.max_drop_pp,a.min_latency_gain_pct)
                config['selected_size']=chosen; save_config()
                print(f'Validation selected {chosen}; selection frozen before test',flush=True)
    csv_dump(a.output/'metrics.csv',rows)
    config.update(status='smoke' if a.smoke else ('diagnostic_reference_mismatch' if mismatches else 'complete'), reference_mismatches=mismatches); save_config()
    report(a.output,rows,chosen,config['status'])
    print('Done:',a.output)


if __name__=='__main__': main()
