"""Целочисленная версия ft4. Запуск после run.py или с готовыми весами."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from model import ROOT, LABELS, load_data, features, patches, predict
from run import write_csv


def quant(x, scale):
    return np.clip(np.rint(x/scale), -127, 127).astype(np.int8)


def header_array(name, x):
    ctype = 'int8_t' if x.dtype == np.int8 else 'int32_t'
    flat = x.flatten()
    lines = [','.join(map(str,flat[i:i+24])) for i in range(0,len(flat),24)]
    return f'static const {ctype} {name}[] PROGMEM = {{\n' + ',\n'.join(lines) + '\n};\n'


def export(folder, verify):
    # Фиксированный размер для скетча. Экспортируем только сеть с 4 фильтрами.
    with np.load(folder/'models/ft4.npz',allow_pickle=False) as z:
        m = dict(z)
    assert m['kernel'].shape == (80,4) and m['dense'].shape == (500,4,4)
    pcm,labels,split = load_data()
    x = np.concatenate([features(a) for a in np.array_split(pcm,18)])
    train = x[split=='train']
    # Симметричная post-training квантизация. Нулевая точка равна нулю.
    # Шкалы входа и активаций определяем только по обучающим записям.
    sx, sk, sd = [float(np.max(np.abs(a)))/127 for a in (train,m['kernel'],m['dense'])]
    qk, qd = quant(m['kernel'],sk), quant(m['dense'],sd)
    b1 = np.rint(m['bias']/(sx*sk)).astype(np.int32)
    def conv(z):
        return patches(z).astype(np.int32) @ qk.astype(np.int32) + b1
    maximum = max(int(conv(quant(a,sx)).max()) for a in np.array_split(train,12))
    divisor = max(1,(maximum+126)//127)
    sh = sx*sk*divisor
    b2 = np.rint(m['out']/(sh*sd)).astype(np.int32)
    assert int(np.max(np.abs(b1)))+80*127**2+divisor < 2**31
    assert int(np.max(np.abs(b2)))+2000*127**2 < 2**31
    # Воспроизводим целочисленное округление скетча. Для argmax общий масштаб
    # четырёх логитов не имеет значения, поэтому Softmax можно пропустить.
    test = x[split=='test']
    y = labels[split=='test']
    xt = quant(test,sx)
    h = np.clip((np.maximum(conv(xt),0)+divisor//2)//divisor,0,127)
    scores = h.reshape(len(y),-1) @ qd.astype(np.int32).reshape(-1,4) + b2
    guess = scores.argmax(1)
    ref = predict(test,m).argmax(1)
    ids = np.array([np.flatnonzero(y==i)[0] for i in range(4)])
    sketch = folder/'UnoSpeech'
    sketch.mkdir(exist_ok=True)
    for name in ['UnoSpeech.ino','inference.h']:
        if sketch.resolve() != (ROOT/'UnoSpeech').resolve():
            (sketch/name).write_bytes((ROOT/'UnoSpeech'/name).read_bytes())
    header = '#pragma once\nstatic const int32_t DIVISOR = '+str(divisor)+';\n'
    for name,arr in [('KERNEL',qk),('BIAS_CONV',b1),('DENSE',qd),('BIAS_DENSE',b2)]:
        header += header_array(name,arr)
    (sketch/'weights.h').write_text(header,encoding='utf-8')
    (sketch/'examples.h').write_text('#pragma once\n'+header_array('EXAMPLES',xt[ids]),encoding='utf-8')
    stats = dict(input_scale=sx,kernel_scale=sk,dense_scale=sd,activation_scale=sh,divisor=divisor,
                 correct=int((guess==y).sum()),n=len(y),changed=int((guess!=ref).sum()),
                 demo_indices=np.flatnonzero(split=='test')[ids].tolist(),
                 demo_predictions=guess[ids].tolist(),verified_native=False)
    if verify:
        # Компилируем только для хоста. Сверяем каждый логит, а не только argmax.
        with tempfile.TemporaryDirectory() as tmp:
            check = Path(tmp)/'check.cpp'
            check.write_text((ROOT/'verify/check.cpp').read_text(encoding='utf-8').replace('../UnoSpeech/',''),encoding='utf-8')
            exe = Path(tmp)/'check'
            subprocess.run(['g++','-std=c++11','-O2','-Wall','-Wextra','-I',str(sketch),str(check),'-o',str(exe)],check=True)
            data = subprocess.run([str(exe)],input=xt.tobytes(),stdout=subprocess.PIPE,check=True)
            np.testing.assert_array_equal(np.frombuffer(data.stdout,dtype=np.int32).reshape(-1,4), scores)
        stats['verified_native'] = True
    print(stats)
    write_csv(folder/'results/int8_predictions.csv',['index','truth','predicted',*LABELS],
              [[i,LABELS[j],LABELS[g],*s] for i,j,g,s in zip(np.flatnonzero(split=='test'),y,guess,scores)])
    (folder/'results/int8.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=ROOT/'rerun')
    parser.add_argument('--verify', action='store_true',help='Проверить все логиты через g++')
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api='blas'):
        export(args.folder,args.verify)
