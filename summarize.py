"""Проверка 150 эпизодов и сводка по выгрузке несглаженных метрик."""
import csv
import re
from collections import Counter
from statistics import median
from pathlib import Path

out = Path('results')
with (out/'loss.csv').open() as f:
    losses = list(csv.DictReader(f))
rows, episodes = [], []
errors = ['cube not lifted', 'cube dropped after lift', 'target not reached']
for name in ('bc_1k','bc_10k','rl_expert'):
    metrics = ['']*4
    if name != 'rl_expert':
        seq = [r for r in losses if r['model']==name]
        assert [int(r['epoch']) for r in seq] == list(range(1,101))
        best = min(seq,key=lambda r:float(r['eval_loss']))
        metrics = [seq[-1]['train_loss'],seq[-1]['eval_loss'],best['eval_loss'],best['epoch']]
    text = (out/(name+'.txt')).read_text()
    ck = 'checkpoints/rl_expert.pt' if name=='rl_expert' else f'logs/{name}/checkpoints/best.pt'
    assert all(line in text.splitlines() for line in ('Seed: 999','Episodes: 50','Checkpoint: '+ck))
    matches = re.findall(r'^Episode (\d+)/50: (.*?) \((\d+) steps\)$',text,re.M)
    assert [int(n) for n,_,_ in matches] == list(range(1,51))
    counts = Counter()
    lengths = []
    for n,result,steps in matches:
        label = result.removeprefix('fail — ')
        assert label in ['success',*errors] and 1<=int(steps)<=600
        if label == 'success':
            lengths.append(int(steps))
        else:
            assert int(steps)==600
        counts[label]+=1
        episodes.append([name,n,label,steps])
    k = counts['success']
    assert f'Success rate: {k}/50 ({2*k:.1f}%)' in text.splitlines()
    rows.append([name,*metrics,f'{k}/50',2*k,*(counts[e] for e in errors),median(lengths) if k else ''])
    print(*rows[-1])
for filename,fields,records in [
    ('comparison','model train_final eval_final eval_best epoch_best SR percent not_lifted dropped target_missed median_success_steps',rows),
    ('episodes','model episode outcome steps',episodes)]:
    with (out/(filename+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(fields.split())
        w.writerows(records)
