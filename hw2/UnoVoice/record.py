import glob, sys, time, wave
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RATE = 16000
TASKS = ['Тишина', 'Ааа', 'Yes', 'No']

def decode(raw):
    a = np.frombuffer(raw, '<u2') if len(raw)==64000 else None
    if a is None or np.any((a >> 10) != np.arange(32000) % 64):
        raise SystemExit('Данные потеряны. Закрой Serial Monitor и повтори запуск.')
    return a & 1023

def save(folder, clips):
    raw = np.concatenate(clips)
    np.save(folder/'adc.npy', raw)
    x = np.concatenate([c.astype(float)-np.median(c) for c in clips])
    with wave.open(str(folder/'voice.wav'),'wb') as w:
        w.setparams((1,2,RATE,0,'NONE','NONE'))
        w.writeframes((x*28000/max(1,np.abs(x).max())).astype('<i2').tobytes())
    fig,(a,b)=plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    a.plot(np.arange(len(raw))/RATE,raw,lw=.5,color='#14666b')
    a.set_ylabel('A0, отсчёты АЦП')
    a.set_title('Сигнал микрофона и спектрограмма')
    frames=np.lib.stride_tricks.sliding_window_view(x,480)[::160]
    spec=np.abs(np.fft.rfft((frames-frames.mean(1,keepdims=True))*np.hanning(480),512))
    db=20*np.log10(np.maximum(spec/max(1,spec.max()),1e-5))
    im=b.imshow(db.T,origin='lower',extent=(.015,7.985,0,8),aspect='auto',cmap='inferno',vmin=-65,vmax=0)
    fig.colorbar(im,ax=[a,b],label='дБ относительно пика спектра')
    b.set(xlabel='Время записи, с',ylabel='Частота, кГц',xlim=(0,8))
    for i,name in enumerate(TASKS):
        a.text(i*2+1,.94,name,transform=a.get_xaxis_transform(),ha='center',va='top',backgroundcolor='white')
        if i:
            for ax in (a,b): ax.axvline(i*2,color='#8f9aa6',ls='--')
    fig.savefig(folder/'voice.png',dpi=150)
    plt.close(fig)

def main():
    import serial
    ports=sorted(set(glob.glob('/dev/cu.*usb*')+glob.glob('/dev/cu.*wch*')))
    if len(sys.argv)>1: ports=[sys.argv[1]]
    if len(ports)!=1:
        sys.exit('Укажи порт после record.py. Найдены '+str(ports))
    folder=Path(__file__).resolve().parent/time.strftime('test_%Y%m%d_%H%M%S')
    folder.mkdir()
    clips=[]
    print('Подключение к',ports[0],flush=True)
    with serial.Serial(ports[0],500000,timeout=4) as s:
        time.sleep(2.5)
        s.reset_input_buffer()
        s.write(b'?')
        if s.readline().strip()!=b'VOICE16':
            sys.exit('Плата не ответила. Проверь Upload проекта UnoVoice и закрой Serial Monitor.')
        for name in TASKS:
            input('Следующая запись — '+name+'. Нажми Enter, дождись «СЕЙЧАС». ')
            time.sleep(.8)
            s.write(b'R')
            print('СЕЙЧАС — '+name,flush=True)
            c=decode(s.read(64000))
            if s.readline().strip()!=b'0':
                sys.exit('Нарушен темп записи. Повтори запуск.')
            clips.append(c)
            print('Готово. Мин / макс / доля крайних значений',c.min(),c.max(),format(np.mean((c==0)|(c==1023)),'.2%'))
    save(folder,clips)
    print('Результаты в папке',folder)

if __name__=='__main__':
    main()
