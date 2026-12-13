"""tiny_conv для одного слова. Все операции обучения и инференса реализованы в NumPy."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent
LABELS = ('silence', 'unknown', 'yes', 'no')
SPLITS = ('train', 'validation', 'test')


def load_data():
    """Проверяем индексы, принадлежность дикторов, контрольные суммы и баланс."""
    with (ROOT / 'data/manifest.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    with np.load(ROOT / 'data/clips.npz', allow_pickle=False) as z:
        pcm = z['pcm']
    assert pcm.shape == (len(rows), 16000) and pcm.dtype == '<i2'
    seen, groups = set(), {}
    for i, row in enumerate(rows):
        digest = hashlib.sha256(pcm[i].tobytes()).hexdigest()
        assert int(row['index']) == i and digest == row['sha256_pcm16'] and digest not in seen
        seen.add(digest)
        group = row['speaker'] or row['source']
        assert groups.setdefault(group, row['split']) == row['split']
    labels = np.array([LABELS.index(r['label']) for r in rows])
    parts = np.array([r['split'] for r in rows])
    assert set(parts) == set(SPLITS)
    for split, count in zip(SPLITS, (72, 12, 24)):
        assert np.all(np.bincount(labels[parts == split], minlength=4) == count)
    return pcm, labels, parts


# Линейно расставляем 42 границы в mel, получая 40 треугольных фильтров.
# Этот открытый вариант предобработки отличается от фронтенда TFLM.
hz = np.fft.rfftfreq(512, 1/16000)
edges = 700 * (10 ** np.linspace(np.log10(1+60/700), np.log10(1+7600/700), 42) - 1)
left, mid, right = edges[:-2], edges[1:-1], edges[2:]
BANK = np.maximum(0, np.minimum((hz[:, None]-left)/(mid-left),
                                 (right-hz[:, None])/(right-mid))).astype('f')
WINDOW = np.hanning(480).astype('f')


def features(pcm):
    """PCM16 [B,16000] → 49 кадров × 40 полос. Нормализация внутри одной записи."""
    signal = np.asarray(pcm, dtype='f') / 32768
    signal -= signal.mean(axis=1, keepdims=True)
    frames = sliding_window_view(signal, 480, axis=1)[:, ::320]
    spectrum = np.fft.rfft(frames * WINDOW, n=512, axis=-1)
    mel = (np.abs(spectrum) ** 2).astype('f') @ BANK
    logmel = np.log(mel + 1e-8)
    return (logmel-logmel.mean((1,2), keepdims=True)) / (logmel.std((1,2), keepdims=True)+1e-5)


def patches(x):
    """SAME при шаге 2. Каждая строка im2col содержит окно 10 × 8."""
    padded = np.pad(x, ((0,0), (4,5), (3,3)))
    view = sliding_window_view(padded, (10,8), axis=(1,2))[:, ::2, ::2]
    return np.ascontiguousarray(view).reshape(-1, 80)


def init(seed):
    rng = np.random.default_rng(seed)
    return dict(kernel=rng.normal(0, (2/80)**.5, (80,8)).astype('f'),
                bias=np.zeros(8, 'f'), dense=rng.normal(0, (1/4000)**.5, (500,8,4)).astype('f'),
                out=np.zeros(4, 'f'))


def forward(cols, model):
    # Индекс канала совпадает в выходе Conv и в тензоре весов Dense.
    h = cols @ model['kernel']
    h += model['bias']
    np.maximum(h, 0, out=h)
    flat = h.reshape(len(cols)//500, -1)
    return flat @ model['dense'].reshape(-1,4) + model['out'], flat


def softmax(z):
    e = np.exp(z-z.max(axis=1, keepdims=True))
    return e/e.sum(axis=1, keepdims=True)


def predict(x, model):
    return softmax(forward(patches(x), model)[0])


def gradient(cols, y, model):
    """Обратный проход для средней cross-entropy. Входные признаки фиксированы."""
    z, h = forward(cols, model)
    dz = softmax(z)
    dz[np.arange(len(y)), y] -= 1
    dz /= len(y)
    ddense = (h.T @ dz).reshape(model['dense'].shape)
    dh = dz @ model['dense'].reshape(-1,4).T
    dh[h <= 0] = 0
    dh = dh.reshape(-1, len(model['bias']))
    return dict(kernel=cols.T @ dh, bias=dh.sum(0), dense=ddense, out=dz.sum(0))


def prune(model, keep=4):
    """Структурный pruning. L1 по ядрам, физическое удаление каналов и связанных строк."""
    assert 0 < keep < len(model['bias'])
    scores = np.abs(model['kernel']).sum(axis=0)
    idx = np.sort(np.argsort(-scores, kind='stable')[:keep])
    reduced = dict(kernel=model['kernel'][:, idx].copy(), bias=model['bias'][idx].copy(),
                   dense=model['dense'][:, idx, :].copy(), out=model['out'].copy())
    return reduced, idx, scores


def fit(model, train, val, seed, epochs, lr, stage, history):
    """Обучение Adam. Для выбора эпохи используются только данные validation."""
    x, y = train
    vx, vy = val
    rng = np.random.default_rng(seed)
    model = {k:v.copy() for k,v in model.items()}
    m = {k:np.zeros_like(v) for k,v in model.items()}
    v = {k:np.zeros_like(w) for k,w in model.items()}
    best_loss, best, step = np.inf, None, 0
    for epoch in range(epochs+1):
        if epoch:
            order = rng.permutation(len(x))
            for start in range(0,len(x),24):
                ix = order[start:start+24]
                # Только train. Сдвиг ±4 кадра с повтором крайнего кадра, без зацикливания.
                t = np.arange(49)[None,:] + rng.integers(-4,5,(len(ix),1))
                xb = x[ix[:,None], np.clip(t,0,48)]
                xb += rng.normal(0, .04, xb.shape).astype('f')
                grads = gradient(patches(xb), y[ix], model)
                step += 1
                for k, g in grads.items():
                    m[k] = .9*m[k] + .1*g
                    v[k] = .999*v[k] + .001*g*g
                    model[k] -= lr * (m[k]/(1-.9**step)) / (np.sqrt(v[k]/(1-.999**step))+1e-8)
        prob = predict(vx, model)
        loss = float(-np.log(np.maximum(prob[np.arange(len(vy)),vy],1e-12)).mean())
        acc = float((prob.argmax(1)==vy).mean())
        history.append([stage, epoch, loss, acc])
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best = {k:w.copy() for k,w in model.items()}
    print(f'{stage}  epoch={best_epoch}  validation_loss={best_loss:.4f}', flush=True)
    return best, best_epoch
