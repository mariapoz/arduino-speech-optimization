from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder=Path(__file__).resolve().parent
def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def plot(source):
    data=table(source/'comparison.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    fig.subplots_adjust(left=.11,right=.95,top=.74,bottom=.2,wspace=.42)
    ink='#17334b'
    colors=['#708ba0','#24787b','#196049']
    fig.suptitle('Что изменилось после сжатия tiny_conv',x=.025,ha='left',fontsize=17,weight='bold',color=ink)
    for i,(ax,key,title) in enumerate(zip(axes,['parameter_bytes','p50_us','hits_96'],['Параметры, байт','Медиана на CPU, мкс','Правильно из 96'])):
        v=[float(r[key]) for r in data]
        ax.barh([2,1,0],v,color=colors,height=.58)
        ax.set_yticks([2,1,0],['8 · FP32','4 · FP32','4 · INT8'] if not i else [])
        ax.set_xlim(0, [89000,174,96][i])
        ax.set_title(title,loc='left',fontsize=12,color=ink,weight='bold')
        for n,y in zip(v,[2,1,0]):
            text=(f'{n:.1f}' if i==1 else f'{int(n):,}'.replace(',',' ')).replace('.',',')
            ax.text(n+ax.get_xlim()[1]*.03,y,text,va='center',color=ink,weight='bold')
        ax.spines[:].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(length=0,colors=ink)
    fig.text(.025,.065,'Число слева — каналы свёртки. Входные признаки подготовлены заранее. Фильтр фона выключен.',color=ink)
    fig.savefig(source/'comparison.png',dpi=150)
    plt.close(fig)

    sweep=table(source/'thresholds.csv')
    fig,ax=plt.subplots(figsize=(9,4.2))
    fig.subplots_adjust(left=.08,right=.95,top=.75,bottom=.18)
    fig.suptitle('Порог фильтра и ошибки на 96 клипах',x=.06,ha='left',weight='bold',color=ink,fontsize=16)
    labels=[r['db'].replace('.',',') for r in sweep]
    x=list(range(len(sweep)))
    for k,color,title in [('false_48','#b1482b','Ложные команды из 48'),('hits_96','#176a63','Всего ошибок из 96')]:
        v=[int(r[k]) if k=='false_48' else 96-int(r[k]) for r in sweep]
        ax.plot(x,v,'o-',color=color,label=title,lw=2)
        for j,n in enumerate(v): ax.text(j,n+1.6,str(n),ha='center',color=color)
    ax.axvspan(2.8,3.2,color='#e7eef4',zorder=-1)
    ax.set_xticks(x,labels)
    ax.set_xlabel('Проверенные пороги, дБ · выделен выбор по train')
    ax.set_ylim(0,48)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.0),ncol=2,frameon=False)
    fig.savefig(source/'thresholds.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    plot(folder/'rerun')
