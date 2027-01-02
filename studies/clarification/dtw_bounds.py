"""Whisper reference alignment. Times are parent-waveform sample indices."""
from common import *
import numpy as np
from scipy.ndimage import median_filter

A=W/"alignment"

def dtw(scores):
    n,m=scores.shape
    dist=np.full((n+1,m+1),np.inf)
    path=np.zeros((n+1,m+1),np.int8)
    dist[0,0]=0
    for i in range(1,n+1):
        prev=dist[i-1];now=dist[i]
        for j in range(1,m+1):
            a,b,d=prev[j-1],prev[j],now[j-1]
            if a<=b and a<=d:k=0;v=a
            elif b<=d:k=1;v=b
            else:k=2;v=d
            now[j]=v-scores[i-1,j-1]
            path[i,j]=k
    i,j=n,m;starts=np.zeros(n,dtype=int)
    while i>0:
        starts[i-1]=j-1
        k=path[i,j]
        i-=int(k!=2);j-=int(k!=1)
    return starts*320

def forced(sid):
    f=np.load(A/"attention"/(sid+".npz"))
    words=f["words"].tolist(); offsets=f["offsets"]; a=f["weights"].astype(float)
    pre=int(f["prefix"])
    a=(a-a.mean(axis=1,keepdims=True))/(a.std(axis=1,keepdims=True)+1e-10)
    probs=median_filter(a,size=(1,1,7),mode="mirror")
    scores=probs.mean(axis=0)[pre-1:-1]
    starts=dtw(scores)
    spans={}
    for i,word in enumerate(words):
        k=offsets[i+1]
        if word.endswith((".",",","?")):k-=1
        spans[word.rstrip(".,?।")]=[int(starts[offsets[i]]),int(starts[k])]
    return spans

if __name__=="__main__":
    out={}
    for sid,s in design()[0].items():
        if not (A/"attention"/(sid+".npz")).is_file():continue
        out[sid]=forced(sid)
        print(sid[:4]," ".join(f"{k} {a/16000:.2f}-{b/16000:.2f}" for k,(a,b) in list(out[sid].items())[-6:]))
    write(A/"forced.json",enc(out))
