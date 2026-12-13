"""Проверка центральной секунды четырёх записей UnoVoice на CPU."""
import argparse
import json
import wave
from pathlib import Path
import numpy as np
from model import ROOT, LABELS, features, patches
from noise_check import dynamic_range
from export_uno import quant

def evaluate(folder):
    with wave.open(str(folder/'voice.wav'), 'rb') as wav:
        assert wav.getparams()[:4] == (1, 2, 16000, 128000)
        pcm = np.frombuffer(wav.readframes(128000), '<i2').reshape(4, 32000)
    adc = np.load(folder/'adc.npy', allow_pickle=False).reshape(4, 32000)
    # Берём одинаковые окна независимо от прогноза и громкости.
    x = pcm[:, 8000:24000]
    level = dynamic_range(x)
    cfg = json.loads((ROOT/'results/int8.json').read_text())
    sx, sk, sd = (cfg[k+'_scale'] for k in ('input','kernel','dense'))
    d = cfg['divisor']
    with np.load(ROOT/'models/ft4.npz', allow_pickle=False) as m:
        cols = patches(quant(features(x), sx)).astype(np.int32)
        acc = cols @ quant(m['kernel'], sk) + np.rint(m['bias']/(sx*sk)).astype(np.int32)
        h = np.clip((np.maximum(acc,0)+d//2)//d,0,127)
        scores = h.reshape(4,-1) @ quant(m['dense'], sd).reshape(-1,4)
        scores += np.rint(m['out']/(cfg['activation_scale']*sd)).astype(np.int32)
    for name, a, db, pred in zip(['silence','aaa','yes','no'], adc, level, scores.argmax(1)):
        print(name, a.min(), a.max(), f'{db:.2f}', LABELS[pred], 'silence' if db < 10.8 else LABELS[pred])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    evaluate(parser.parse_args().folder)
