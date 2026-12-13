"""Запуск: python run.py. Результаты по умолчанию сохраняются отдельно от эталонного запуска."""
import argparse
import csv
import json
import platform
import sys
import time
import tracemalloc
import gc
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
from model import (ROOT, LABELS, load_data, features, predict, fit, prune, init,
                   patches, gradient, forward, softmax)


def write_csv(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


def check_derivatives(x, y):
    # Проверяем несколько параметров каждого тензора конечными разностями в FP64.
    rng = np.random.default_rng(42)
    model = {k:w.astype(float) for k,w in init(42).items()}
    cols = patches(x[:3].astype(float))
    def loss():
        p = softmax(forward(cols, model)[0])
        return -np.log(p[np.arange(3), y[:3]]).mean()
    grads = gradient(cols, y[:3], model)
    for k,w in model.items():
        for i in rng.choice(w.size, min(5,w.size), replace=False):
            old = w.flat[i]
            w.flat[i] = old+1e-6
            plus = loss()
            w.flat[i] = old-1e-6
            minus = loss()
            w.flat[i] = old
            np.testing.assert_allclose((plus-minus)/2e-6, grads[k].flat[i], atol=2e-6, rtol=2e-4)


def measure(models, x):
    # Для каждого запроса все модели получают одну запись в случайном порядке.
    # Копирование в im2col, свёртка, ReLU, Dense и Softmax входят в замер.
    rng = np.random.default_rng(2026)
    batches = [x[i:i+1] for i in rng.permutation(len(x))]
    timings = {name:[] for name in models}
    for model in models.values():
        for a in batches[:40]:
            predict(a, model)
    gc.collect()
    gc.disable()
    try:
        for i in range(960):
            a = batches[i % len(x)]
            for name in rng.permutation(list(models)).tolist():
                m = models[name]
                t = time.perf_counter_ns()
                predict(a, m)
                timings[name].append((time.perf_counter_ns()-t)/1000)
    finally:
        gc.enable()
    # Отдельный замер временных выделений. Вход и веса созданы до старта трассировки.
    peaks = {}
    for name,m in models.items():
        samples = []
        for a in batches[:25]:
            tracemalloc.start()
            predict(a,m)
            samples.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        peaks[name] = int(np.median(samples))
    return timings, peaks


def main(out):
    dest = out / 'results'
    weights = out / 'models'
    dest.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    pcm, y, split = load_data()
    x = np.concatenate([features(a) for a in np.array_split(pcm, 18)])
    def part(s):
        return x[split==s], y[split==s]
    train, val = part('train'), part('validation')
    check_derivatives(*train)
    hist = []
    base, epoch = fit(init(17), train, val, 18, 35, .001, 'base8', hist)
    models = {'base8':base}
    session = {'base_epoch':epoch, 'python':sys.version,'platform':platform.platform(),
               'numpy':np.__version__, 'threadpools':threadpool_info()}
    # Контроль с тем же дополнительным обучением, но с сохранением всех каналов.
    models['control8'], session['control_epoch'] = fit(base, train,val,19,15,.0003,'control8',hist)
    for n in (4,2):
        cut, idx, scores = prune(base,n)
        mask = {k:w.copy() for k,w in base.items()}
        mask['dense'][:,np.setdiff1d(np.arange(8),idx),:] = 0
        np.testing.assert_allclose(predict(val[0],mask),predict(val[0],cut),atol=2e-6,rtol=2e-5)
        session['l1'] = scores.tolist()
        session[f'keep{n}'] = idx.tolist()
        models[f'cut{n}'] = cut
        models[f'ft{n}'],session[f'ft{n}_epoch'] = fit(cut,train,val,19,15,.0003,f'ft{n}',hist)
    write_csv(dest/'history.csv',['stage','epoch','val_cross_entropy','val_accuracy'],hist)
    # Только после фиксации всех весов оцениваем тестовую выборку.
    test, yt = part('test')
    times, peaks = measure(models,test)
    write_csv(dest/'latency_us.csv',list(times), zip(*times.values()))
    rows, conf, pred = [], [], []
    for name,m in models.items():
        path = weights / (name+'.npz')
        np.savez(path, **m)
        prob = predict(test,m)
        guess = prob.argmax(1)
        cm = np.zeros((4,4),dtype=int)
        np.add.at(cm,(yt,guess),1)
        for label,line in zip(LABELS,cm):
            conf.append([name,label,*line])
        for i,truth,decision,p in zip(np.flatnonzero(split=='test'),yt,guess,prob):
            pred.append([name,i,LABELS[truth],LABELS[decision],*p])
        n = len(m['bias'])
        correct = np.diag(cm)
        f1 = 2*correct / (cm.sum(0)+cm.sum(1))
        recalls = correct / cm.sum(1)
        params = sum(w.size for w in m.values())
        row = [name,n,params,500*n*80+500*n*4,4*params,path.stat().st_size,
               (1960+500*n)*4, peaks[name],*np.percentile(times[name],[50,95]),
               correct.sum()/len(yt),f1.mean(),recalls[2],recalls[3],
               int(cm[:2,2:].sum())]
        print(name,cm.tolist(), 'p50, p95, acc, f1', np.round(row[8:12],4))
        rows.append(row)
    write_csv(dest/'metrics.csv',['model','channels','params','mac','fp32_bytes','npz_bytes',
              'input_plus_conv_bytes','traced_peak_bytes','p50_us','p95_us','accuracy',
              'macro_f1','recall_yes','recall_no','false_commands_of_48'],rows)
    write_csv(dest/'confusion.csv',['model','true_label',*LABELS],conf)
    write_csv(dest/'predictions.csv',['model','index','truth','prediction',*LABELS],pred)
    (dest/'environment.json').write_text(json.dumps(session,indent=2),encoding='utf-8')


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--out',type=Path,default=ROOT/'rerun')
    with threadpool_limits(limits=1, user_api='blas'):
        main(args.parse_args().out)
