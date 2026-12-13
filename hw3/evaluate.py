"""Recompute the HW3 tables from HW2 checkpoints without changing HW2."""
import csv, io, json, platform, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HW = HERE.parent/'hw2'
sys.path.insert(0,str(HW))
from model import LABELS, load_data, features
from noise_check import dynamic_range

def read(name):
    with (HW/'results'/name).open() as f:
        return list(csv.DictReader(f))

def save(name, header, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)

def benchmark(x):
    # Feed the exact stored HW2 weights and identical feature windows to C++.
    payload=bytearray()
    for name in ['base8','ft4']:
        with np.load(HW/'models'/(name+'.npz')) as z:
            for k in ['kernel','bias','dense','out']:
                payload.extend(z[k].astype('=f4').tobytes())
    payload.extend(x.astype('=f4').tobytes())
    scale=json.loads((HW/'results/int8.json').read_text())['input_scale']
    payload.extend(np.clip(np.rint(x/scale),-127,127).astype('b').tobytes())
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'bench'
        subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off',str(HERE/'bench.cpp'),'-o',str(exe)],check=True)
        raw=subprocess.check_output([str(exe)],input=payload)
    (OUT/'timing.csv').write_bytes(raw)
    return list(csv.DictReader(io.StringIO(raw.decode())))

def main():
    pcm,y,split=load_data()
    level=dynamic_range(pcm)
    train=split=='train'
    # Equal weight for missing background and suppressing speech, as in HW2.
    grid=np.arange(301)/10
    cut=level[train,None]<grid
    loss=((~cut[y[train]==0]).mean(0)+cut[y[train]!=0].mean(0))/2
    threshold=grid[loss.argmin()]
    assert threshold==10.8
    test=np.flatnonzero(split=='test')
    truth=y[test]
    timed=benchmark(features(pcm[test]))
    results=[]
    for name,c,width in [('base8',8,4),('ft4',4,4),('ft4_int8',4,1)]:
        rows=[r for r in timed if r['model']==name]
        ref={int(r['index']):LABELS.index(r.get('prediction',r.get('predicted')))
             for r in read('int8_predictions.csv' if width==1 else 'predictions.csv')
             if r.get('model',name)==name}
        pred=np.array([ref[i] for i in test])
        assert sorted((int(r['repeat']),int(r['test_row'])) for r in rows)==[(k,i) for k in range(10) for i in range(96)]
        assert all(int(r['prediction'])==pred[int(r['test_row'])] for r in rows)
        us=np.array([int(r['ns']) for r in rows])/1000
        # Biases are 32-bit in all variants. Fused layers only need one input and four scores.
        results.append([name,42000*c,2080*c*width+4*(c+4),1960*width+16,
                        *np.round(np.percentile(us,[50,95]),3),int(sum(pred==truth))])
    save('comparison.csv','model mac parameter_bytes input_and_scores_bytes p50_us p95_us hits_96',results)
    # pred now contains the verified INT8 decisions. No test-based threshold selection.
    sweep=[]
    for db in [0,5,8,threshold,12,15,20]:
        skip=level[test]<db
        gated=np.where(skip,0,pred)
        sweep.append([db,int(sum(skip)),int(sum(gated==truth)),int(sum((truth<2)&(gated>=2))),
                      *[int(sum((truth==k)&(gated==k))) for k in (2,3)]])
    save('thresholds.csv','db skipped_96 hits_96 false_48 yes_24 no_24',sweep)
    assert sweep[3][1:4]==[26,78,7]
    ms=np.array([int(r['us']) for r in read('uno/serial.csv')])/1000
    assert len(ms)==4
    # Optimistic bound if all feature extraction, audio and gate costs were zero.
    print('Uno mean, ms',ms.mean(),'with early exit, projected ms',ms.mean()*70/96)
    print(results,sweep)
    env=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
             compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    (OUT/'environment.json').write_text(json.dumps(env,indent=2)+'\n')

if __name__=='__main__':
    OUT=HERE/'rerun'
    OUT.mkdir(exist_ok=True)
    main()
