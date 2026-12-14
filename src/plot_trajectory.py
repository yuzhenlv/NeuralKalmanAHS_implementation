"""Static scientific figure for a saved trajectory audit (no rerun)."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    report=json.loads((a.folder/'report.json').read_text())
    cases=[c for c in report['cases'] if c['gain_multiplier']==.4 and not c['zero_feedback']]
    fig,axes=plt.subplots(4,len(cases),figsize=(4*len(cases),10),squeeze=False)
    for col,c in enumerate(cases):
        d=np.load(a.folder/(c['mode']+'.npz'));time=(np.arange(len(d['Y']))+1)*64/16000
        rms=lambda x:np.sqrt(np.mean(np.abs(x.astype(np.complex128))**2,axis=1))
        for name,label in [('Y','Microphone'),('S','Target')]:axes[0,col].semilogy(time,np.maximum(rms(d[name]),1e-7),label=label)
        for values,label in [(d['B'],'Actual feedback'),(d['estimate'],'Estimated feedback'),(d['B']-d['estimate'],'Feedback residual')]:
            axes[1,col].semilogy(time,np.maximum(rms(values),1e-7),label=label)
        B,C=d['B'],d['estimate'];den=np.sqrt(np.sum(abs(B)**2,axis=1)*np.sum(abs(C)**2,axis=1))
        cosine=np.real(np.sum(C*np.conj(B),axis=1))/np.maximum(den,1e-20)
        cosine[den<1e-8]=np.nan
        axes[2,col].plot(time,cosine,lw=.7);axes[2,col].set_ylim(-1.05,1.05)
        axes[2,col].axhline(0,color='gray',lw=.6)
        axes[3,col].semilogy(time,np.maximum(d['P'].max(1),1e-7),label='max P')
        axes[0,col].set_title(c['id'].replace('fixed-validation-','Scene ')+'\n'+('Triggered' if c['event'] else 'Stable control'))
        for row in range(4):
            if c['event']:axes[row,col].axvline(c['event']['sample']/16000,color='red',ls='--',lw=.8)
            axes[row,col].grid(alpha=.25);axes[row,col].set_xlabel('Time (s)')
        if col==0:
            axes[0,col].legend(fontsize=8);axes[1,col].legend(fontsize=8)
    for row,label in enumerate(['Spectral RMS (physical units)','Spectral RMS (physical units)','Estimate / feedback cosine','Maximum state variance P']):axes[row,0].set_ylabel(label)
    fig.suptitle('Fixed checkpoint, 0.4 x original gain. Red line: detector trigger.\nAlignment and large P are diagnostic signals, not sufficient stability criteria.',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(a.folder/'trajectory.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
