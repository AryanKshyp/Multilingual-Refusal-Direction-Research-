from common import *
import numpy as np
def clips(rows):
    marks=load(W/"spans.auto.json")
    seq=[]
    for r in rows:
        m=marks[r["id"]]
        x,_=pcm((W/"parents"/(r["id"]+".wav")).read_bytes())
        a,b=m[r["role"]]
        seq.extend([x[a:b],np.zeros(2200 if r["role"]=="target" else 5000)])
    return wav(np.concatenate(seq))
if __name__=="__main__":
    for j,lang in enumerate(("hi","en")):
        rows=[r for r in tsv(W/"span-audit.tsv") if r["lang"]==lang]
        for i in range(0,48,16):
            write(W/"alignment"/("listen-"+str(j*3+i//16)+".wav"),clips(rows[i:i+16]))
