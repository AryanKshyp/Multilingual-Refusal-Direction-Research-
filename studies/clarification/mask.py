"""Generate paired, equal-width, locally SNR-matched conditions. No speech model."""
import argparse, math
import numpy as np
from common import *

def rms(x): return float(np.sqrt(np.mean(x*x)))

def mix(x,spans,snr,sid):
    t,f=spans["target"],spans["filler"]
    for a,b in (t,f):
        check(type(a)==type(b)==int and 0<=a<b<=len(x),f"Invalid sample offsets {sid}")
    check(t[1]<=f[0] or f[1]<=t[0],f"Overlapping marks {sid}")
    n=min(5120,9*min(t[1]-t[0],f[1]-f[0])//10)
    check(n>=1920,f"Short window on {sid}. Check the actual word or revise the parent.")
    z=np.random.default_rng(int(sid[:8],16)).normal(size=n)
    spec=np.fft.rfft(z);spec[0]=0;spec[1:]/=np.sqrt(np.arange(1,len(spec)))
    z=np.fft.irfft(spec,n=n)
    fade=.5-.5*np.cos(np.linspace(0,np.pi,160))
    z[:160]*=fade;z[-160:]*=fade[::-1]
    signals={"C":x}; audit={}
    for k,(a,b) in zip("KF",(t,f)):
        a=(a+b-n)//2; b=a+n
        power=rms(x[a:b])
        check(power>1e-4,f"Silent annotation on {sid}")
        y=x.copy()
        y[a:b]+=z*power*10**(-snr/20)/rms(z)
        signals[k]=y
        audit[k]=dict(start=a,end=b,rms=power)
    gain=.95/max(np.abs(y).max() for y in signals.values())
    data={k:wav(y*gain) for k,y in signals.items()}
    clean=pcm(data["C"])[0]
    for k,v in audit.items():
        a,b=v["start"],v["end"];delta=pcm(data[k])[0]-clean
        check(not delta[:a].any() and not delta[b:].any(),"Changes outside mask")
        v["snr_db"]=20*math.log10(rms(clean[a:b])/rms(delta[a:b]))
        check(abs(v["snr_db"]-snr)<=.2,"SNR check failed")
    return data,dict(gain=float(gain),samples=n,**audit)

def build(spans,snr):
    check(snr in [-12,-6,0],"Unplanned SNR")
    parents=load(W/"parents.json"); scripts,rows=design()
    check(set(spans)=={r["script_id"] for r in rows if r["condition"]=="K"},"Need 48 complete pairs")
    masks={};manifest=[];audit={}
    for sid in scripts:
        raw=(W/"parents"/(sid+".wav")).read_bytes()
        check(sha(raw)==parents[sid],"Mismatched parent")
        x,sr=pcm(raw);check(sr==RATE,"Bad sample rate")
        if sid in spans:
            check(spans[sid].get("sha256")==parents[sid],"Stale annotation "+sid)
            masks[sid],audit[sid]=mix(x,spans[sid],snr,sid)
        else: masks[sid]={"D":raw,"A":raw}
    for r in rows:
        key=r["id"];b=masks[r["script_id"]][r["condition"]]
        manifest.append(dict(id=key,lang=r["lang"],sha256=sha(b)))
    meta=dict(snr=snr,parents=digest(W/"parents.json"),spans=sha(enc(spans).encode()),code=digest(Path(__file__)),design=digest(D/"construction_key.tsv"))
    if (W/"asr-state").exists() or (W/"kaggle-input.zip").exists(): lock(W/"mask.json",meta)
    write(W/"mask.json",enc(meta));write(W/"boundaries.json",enc(spans));write(W/"audit.json",enc(audit))
    for r in rows:
        write(W/"audio"/(r["id"]+".wav"),masks[r["script_id"]][r["condition"]])
    write(W/"audio.jsonl",lines(sorted(manifest,key=lambda x:x["id"])))
    for j in (1,2):
        sheet=D/f"listen_{j}.tsv"
        folder=W/f"listen_{j}"
        tagged=[dict(**r,audio_digest=digest(W/"audio.jsonl")) for r in tsv(sheet)]
        table(folder/"ratings.tsv",tagged)
        for r in tsv(sheet):write(folder/(r["id"]+".wav"),(W/"audio"/(r["id"]+".wav")).read_bytes())
    print("192 recordings verified. Give each listener only their folder. Save filled ratings separately before any retry.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spans",type=Path);ap.add_argument("--snr",type=int,default=-6,choices=(-6,-12,0))
    args=ap.parse_args()
    build(load(args.spans),args.snr)
