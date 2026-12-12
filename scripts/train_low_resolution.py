"""Controlled low-resolution adaptation of the paired Pet baseline (M3)."""
import argparse
import csv
import json
import random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from eval_resolution import (PetView, read_split, locate_images, verify_split, load_model,
    sha256, evaluate, complexity, benchmark, timing, csv_dump, select, MEAN, STD, MODEL)

SIZES = (224, 192, 160)

class TrainView(PetView):
    def __init__(self, root, rows, size):
        super().__init__(root, rows, size)
        self.transform = T.Compose([
            T.RandomResizedCrop(size, interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(), T.ColorJitter(.2, .2, .2, .05),
            T.ToTensor(), T.Normalize(MEAN, STD)])


def train_epoch(model, loader, optimizer):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total = count = correct = 0
    for x, y, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        count += len(y)
        correct += int((logits.argmax(1) == y).sum())
    return {'loss': total/count, 'train_accuracy_pct': 100*correct/count}

class NullWriter:
    def writerow(self, row): pass


def subset(rows, n=2):
    return [r for c in range(37) for r in [x for x in rows if x[1] == c][:n]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--reference', type=Path, default=Path('results/resolution/seed42-cpu/config.json'))
    p.add_argument('--data', type=Path, default=Path('data/pet'))
    p.add_argument('--split', type=Path, default=Path('results/random-erasing/seed42/split.csv'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if min(a.threads,a.batch_size,a.epochs)<1 or a.lr<=0: p.error('Invalid settings')
    if a.output.exists(): p.error('Output exists; choose a new directory')
    ref = json.loads(a.reference.read_text(encoding='utf-8-sig'))
    if ref.get('status') != 'complete': p.error('Reference must be a complete resolution run')
    checkpoint_hash, split_hash = sha256(a.checkpoint), sha256(a.split)
    if checkpoint_hash != ref['checkpoint_sha256'] or split_hash != ref['split_sha256']:
        p.error('Checkpoint or split does not match phase 1')
    groups = read_split(a.split)
    images = locate_images(a.data)
    class_map, checked = verify_split(groups, images)
    if class_map != ref['class_map']: p.error('Class map mismatch')
    torch.set_num_threads(a.threads)
    if a.smoke:
        groups = {k:subset(v) for k,v in groups.items()}
        a.epochs = 1
    a.output.mkdir(parents=True)
    import platform, timm, torchvision
    config = dict(status='running', smoke=a.smoke, model=MODEL, sizes=SIZES,
        checkpoint_sha256=checkpoint_hash, split_sha256=split_hash, class_map=class_map,
        official_identities_checked=checked, seed=42, epochs=a.epochs, lr=a.lr,
        weight_decay=.01, optimizer='AdamW', threads=a.threads, batch_size=a.batch_size,
        device='cpu', dtype='float32', platform=platform.platform(), processor=platform.processor(),
        torch=torch.__version__, timm=timm.__version__, torchvision=torchvision.__version__,
        timing_batch=1, warmup=2 if a.smoke else 20, repeats=3 if a.smoke else 100,
        rounds=1 if a.smoke else 3, max_drop_pp=2., min_latency_gain_pct=20.,
        macs_scope='Conv2d + Linear', train_augmentation='RandomResizedCrop bicubic, flip, color jitter .2/.2/.2/.05; no Random Erasing')
    def save(): (a.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    save()
    models = {}
    history = []
    for size in SIZES:
        torch.manual_seed(42); random.seed(42)
        model = load_model(a.checkpoint)
        optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
        loader = DataLoader(TrainView(images,groups['train'],size),batch_size=a.batch_size,shuffle=True,
                            generator=torch.Generator().manual_seed(42),num_workers=0)
        best = -1
        for epoch in range(1,a.epochs+1):
            tr = train_epoch(model,loader,optimizer)
            model.eval()
            val = evaluate(model,PetView(images,groups['val'],size),a.batch_size,size,'val',NullWriter())
            history.append(dict(size=size,epoch=epoch,**tr,val_accuracy_pct=val['accuracy_pct'],val_macro_f1_pct=val['macro_f1_pct']))
            csv_dump(a.output/'training.csv',history)
            if val['accuracy_pct'] > best:
                best=val['accuracy_pct']
                torch.save(model.state_dict(),a.output/f'finetuned_{size}.pt')
            print(f'{size} epoch {epoch}/{a.epochs}: loss={tr["loss"]:.4f} val={val["accuracy_pct"]:.2f}%',flush=True)
        models[size]=load_model(a.output/f'finetuned_{size}.pt')
    config['trained_checkpoint_sha256']={str(s):sha256(a.output/f'finetuned_{s}.pt') for s in SIZES}
    # Also remeasure original checkpoint at all three resolutions on the same machine/session.
    original=load_model(a.checkpoint)
    variants={(kind,s):(original if kind=='resize' else models[s]) for kind in ('resize','finetune') for s in SIZES}
    torch.manual_seed(42)
    samples={s:torch.randn(1,3,s,s) for s in SIZES}
    stats={k:complexity(m,samples[k[1]]) for k,m in variants.items()}
    times={k:[] for k in variants}; raw=[]; rng=random.Random(42)
    for rnd in range(config['rounds']):
        order=list(variants); rng.shuffle(order)
        for k in order:
            ts=benchmark(variants[k],samples[k[1]],config['warmup'],config['repeats'])
            times[k].extend(ts)
            raw.extend(dict(variant=k[0],size=k[1],round=rnd+1,iteration=i+1,latency_ms=t) for i,t in enumerate(ts))
    csv_dump(a.output/'timings.csv',raw)
    for k in variants: stats[k].update(timing(times[k]))
    rows=[]
    with (a.output/'predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(('variant','split','size','image','target','prediction','correct'))
        class Writer:
            def __init__(self,kind): self.kind=kind
            def writerow(self,row): w.writerow((self.kind,*row))
        for split in ('val','test'):
            for (kind,s),model in variants.items():
                q=evaluate(model,PetView(images,groups[split],s),a.batch_size,s,split,Writer(kind))
                rows.append(dict(variant=kind,split=split,size=s,**q,**stats[(kind,s)]))
                print(f'{kind} {split} {s}: {q["accuracy_pct"]:.2f}% | {stats[(kind,s)]["latency_ms"]:.3f} ms',flush=True)
                if not a.smoke and kind=='resize' and s==224 and q['correct'] != {'val':627,'test':2943}[split]:
                    config['status']='reference_mismatch'; save(); raise RuntimeError('Original 224 accuracy mismatch')
            if split=='val':
                config['selected_size']=select([r for r in rows if r['variant']=='finetune'],2.,20.)
                save(); print('Frozen validation selection:',config['selected_size'],flush=True)
    csv_dump(a.output/'metrics.csv',rows)
    config['status']='smoke' if a.smoke else 'complete'; save()
    lines=['# Low-resolution adaptation','',f"Status: {config['status']}; validation-selected size: {config['selected_size']}", '', '| Variant | Size | Test Acc (%) | Macro-F1 (%) | Params | MACs | Latency (ms) | P95 (ms) | Images/s |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['split']=='test': lines.append(f"| {r['variant']} | {r['size']} | {r['accuracy_pct']:.2f} | {r['macro_f1_pct']:.2f} | {r['parameters']} | {r['conv_linear_macs']} | {r['latency_ms']:.3f} | {r['p95_ms']:.3f} | {r['throughput_img_s']:.2f} |")
    lines += ['', 'Compare fine-tuned low-resolution branches with equally fine-tuned 224 control. Selection uses validation only. CPU FP32 batch-1 forward timing excludes preprocessing. Smoke results are not evidence.']
    (a.output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,4.5))
        for kind in ('resize','finetune'):
            rs=[r for r in rows if r['variant']==kind and r['split']=='test']
            ax.plot([r['latency_ms'] for r in rs],[r['accuracy_pct'] for r in rs],'o-',label=kind)
            for r in rs: ax.annotate(str(r['size']),(r['latency_ms'],r['accuracy_pct']),xytext=(4,4),textcoords='offset points')
        ax.set(xlabel='CPU forward latency (ms)',ylabel='Test accuracy (%)'); ax.legend(); fig.tight_layout(); fig.savefig(a.output/'accuracy_latency.png',dpi=180); plt.close(fig)
    except ImportError: pass

if __name__=='__main__': main()
