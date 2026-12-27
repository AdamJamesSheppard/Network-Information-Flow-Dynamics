"""Run from the study directory after generating all outputs."""
import csv
from pathlib import Path
import numpy as np

for name in ['verifier.csv','verifier.log','hidden.log','wide.log','summary.log']:
    assert Path(name).read_bytes()==(Path('results')/name).read_bytes(),name
rows=list(csv.DictReader(open('verifier.csv')))
assert len(rows)==23
for row in rows:
    name=row['case']+'_'+row['policy']+row['budget']
    with np.load(name+'.npz') as z:
        c=z['accuracy'][50:]
        assert c.shape==(50,1200)
        assert np.allclose([c.mean()/72,(c<51).mean(),(c<51).any(0).mean()],
                           [float(row[k]) for k in ('post_accuracy','below','ever_below')])
for group in ['hidden','stress']:
    saved={}
    for file in sorted(Path('.').glob(group+'_*.npz')):
        with np.load(file) as z:
            assert np.all(z['checks'].sum(0)==1200)
            assert z['correct'].shape==(100,400)
            if saved:
                assert np.array_equal(shock,z['shock'])
            shock=z['shock']
            saved[file.stem.split('_')[1]]=z['correct']<51
    assert len(saved)==(4 if group=='hidden' else 5)
    if group=='stress':
        for measure in [lambda b:b.mean(0),lambda b:b.any(0).astype(float)]:
            delta=100*(measure(saved['adaptive'])-measure(saved['simple']))
            half=1.96*delta.std(ddof=1)/np.sqrt(delta.size)
            print('Difference and approximate 95% interval (pp)',delta.mean(),delta.mean()-half,delta.mean()+half)
print('All checks passed.')
