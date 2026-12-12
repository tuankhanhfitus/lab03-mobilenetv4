import argparse, csv, json, statistics, hashlib, math
from collections import Counter, defaultdict
from pathlib import Path

def verify(root):
    def read(name):
        with (root/name).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
    cfg=json.loads((root/'config.json').read_text(encoding='utf-8'))
    assert cfg['status']=='complete' and not cfg['smoke']
    groups=defaultdict(list); timings=defaultdict(list); identities={}; checked=[]
    for r in read('predictions.csv'): groups[(r.get('variant','resize'),r['split'],r['size'])].append(r)
    for r in read('timings.csv'): timings[(r.get('variant','resize'),r['size'])].append(float(r['latency_ms']))
    for m in read('metrics.csv'):
        v,s,z=m.get('variant','resize'),m['split'],m['size']; rows=groups.pop((v,s,z)); n=len(rows)
        ids={r['image']:int(r['target']) for r in rows}; assert len(ids)==n
        assert ids==identities.setdefault(s,ids)
        assert n=={'val':736,'test':3669}[s]==int(m['images'])
        tp=Counter(); actual=Counter(); predicted=Counter(); correct=0
        for r in rows:
            a,b=int(r['target']),int(r['prediction']); assert 0<=a<37 and 0<=b<37
            actual[a]+=1; predicted[b]+=1; assert int(r['correct'])==int(a==b)
            if a==b: tp[a]+=1; correct+=1
        f1=100*sum(2*tp[c]/(actual[c]+predicted[c]) if actual[c]+predicted[c] else 0 for c in range(37))/37
        t=timings[(v,z)]; assert len(t)==cfg['rounds']*cfg['repeats'] and min(t)>0
        assert correct==int(m['correct'])
        for k,x in [('accuracy_pct',100*correct/n),('macro_f1_pct',f1),('latency_ms',statistics.mean(t)),('p95_ms',sorted(t)[math.ceil(.95*len(t))-1]),('throughput_img_s',1000/statistics.mean(t))]:
            assert abs(float(m[k])-x)<1e-5,(v,s,z,k,m[k],x)
        checked.append({'variant':v,'split':s,'size':int(z),'images':n,'correct':correct})
    assert not groups and not (identities['val'].keys() & identities['test'].keys())
    assert set(identities)=={'val','test'}
    hashes={}
    for size,expected in cfg.get('trained_checkpoint_sha256',{}).items():
        f=root/f'finetuned_{size}.pt'
        if f.exists():
            assert hashlib.sha256(f.read_bytes()).hexdigest()==expected; hashes[size]='match'
        else: hashes[size]='not supplied (external artifact)'
    return {'status':'PASS','metric_rows':len(checked),'prediction_rows':sum(x['images'] for x in checked),'timing_rows':sum(map(len,timings.values())),'checkpoint_checks':hashes,'scope':'Saved predictions and timings only; no model inference or training rerun. Parameters/MACs not independently profiled.','rows':checked}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); a=p.parse_args(); print(json.dumps(verify(a.root),indent=2))
