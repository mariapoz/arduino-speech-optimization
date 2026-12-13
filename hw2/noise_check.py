"""Анализ ошибок после основного эксперимента. Запуск из каталога hw2."""
import argparse
import csv
from pathlib import Path
import numpy as np
from model import ROOT, LABELS, load_data, features, predict
from run import write_csv


def dynamic_range(pcm):
    # Полсотни блоков по 20 мс на клип. Единица под логарифмом исключает log(0).
    x = pcm.astype(np.float64)
    x -= x.mean(1,keepdims=True)
    power = np.mean(x.reshape(-1,50,320)**2,axis=2)
    lo, hi = np.percentile(10*np.log10(1+power), [10,90], axis=1)
    return hi-lo


def experiment(folder):
    pcm, y, split = load_data()
    level = dynamic_range(pcm)
    train = split == 'train'
    # Поиск порога по train. Ошибка на речи и ошибка на фоне имеют одинаковый вес.
    # При равенстве баллов берём меньший порог, чтобы отсечь меньше речи.
    candidates = np.arange(0, 301)/10
    cut = level[train,None] < candidates[None,:]
    loss = .5*((~cut[y[train]==0]).mean(0) + cut[y[train]!=0].mean(0))
    threshold = candidates[loss.argmin()]
    print('Порог по train, дБ', threshold)
    for s in ('train','validation','test'):
        print(s,'фон отсеян',int(((split==s)&(y==0)&(level<threshold)).sum()),
              'речевых записей отсеяно',int(((split==s)&(y!=0)&(level<threshold)).sum()))
    test = split=='test'
    ids = np.flatnonzero(test)
    truth, x = y[test], features(pcm[test])
    data = []
    for model in ['base8','ft4','ft4_int8']:
        if model=='ft4_int8':
            with (folder/'results/int8_predictions.csv').open(encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            assert [int(r['index']) for r in rows] == list(ids)
            raw = np.array([LABELS.index(r['predicted']) for r in rows])
        else:
            with np.load(folder/'models'/(model+'.npz'),allow_pickle=False) as m:
                raw = predict(x,dict(m)).argmax(1)
        # При небольшом перепаде энергии считаем фрагмент фоном. Модель не меняется.
        gated = np.where(level[test]<threshold,0,raw)
        for label,pred in [('original',raw),('gate',gated)]:
            hits = int((pred==truth).sum())
            false = int(((truth<2)&(pred>=2)).sum())
            data.append([model,label,threshold,hits,hits/len(ids),false,
                         int(((truth>=2)&(truth==pred)).sum())])
            print(model,label,'верно',hits,'из 96, ложных команд',false,'из 48')
    write_csv(folder/'results/noise_check.csv',
              ['model','mode','threshold_db','correct','accuracy','false_commands_of_48','correct_commands_of_48'],data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=ROOT)
    experiment(parser.parse_args().folder)
