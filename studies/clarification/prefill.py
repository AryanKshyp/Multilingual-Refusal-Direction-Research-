"""Reconcile Whisper forced times with exact engine replay clocks and silence."""
from common import *
from dtw_bounds import forced,A
import numpy as np
import re

def eng(log,x,name):
    events=log['words']
    ix=next(i for i,r in enumerate(events) if r[0]==name)
    a,b=(round(events[i][2]*RATE/log['rate']) for i in (ix,ix+1))
    b=min(len(x),b)
    # eSpeak's END event includes its trailing pause. Only trim confirmed quiet borders.
    active=np.flatnonzero(abs(x[a:b])>.0025)
    check(len(active)>0,"Empty English event")
    return [max(a,a+int(active[0])-80),min(b,a+int(active[-1])+81)]

def hin(log,s,name):
    phones=log['phones']
    fields=s["utterance"].split("कीजिए, ")[-1].split()
    chunks="".join(p[0] for p in phones)
    start=chunks.rindex(",")+1
    matches=list(re.finditer(r"\S+",chunks[start:]))
    check(len(matches)==len(fields)==5 and matches[fields.index("ज़रा")].group().startswith("z"),"Piper word mapping")
    match=matches[fields.index(name)]
    a=start+match.start();b=start+match.end()
    check(phones[a-1][0]==phones[b][0]==" ","Piper gap not a space")
    return [round((phones[a-1][1]+phones[a][1])/2),round((phones[b-1][2]+phones[b][2])/2)]

def main():
    english=load(A/"english.json");hindi=load(A/"hindi.json")
    scripts,rows=design();hashes=load(W/"parents.json")
    marks={};audit=[];flags={}
    for r in rows:
        if r["condition"]!="K":continue
        sid=r["script_id"];s=scripts[sid];en=r["lang"]=="en"
        path=W/"parents"/(sid+".wav")
        check(digest(path)==hashes[sid]==str(np.load(A/"attention"/(sid+".npz"))["sha"]),"Stale timestamps")
        x,_=pcm(path.read_bytes())
        dt=forced(sid)
        log=(english if en else hindi)[sid]
        check(log["exact"],"Require byte-identical cross-check")
        m=marks[sid]=dict(sha256=hashes[sid])
        flags[sid]=[]
        for what,word in [("target",r["mask_word"]),("filler","please" if en else "ज़रा")]:
            t=dt[word]
            q=eng(log,x,word) if en else hin(log,s,word)
            # Clamp to timing evidence from the exact parent, in particular at pauses.
            # English has hard event limits. Hindi uses midpoint of inter-word blank intervals.
            def blend(i):
                change=max(-240,min(240,round((t[i]-q[i])/4)))
                if en:change=max(0,change) if i==0 else min(0,change)
                return q[i]+change
            a,b=blend(0),blend(1)
            if not en and what=="filler":
                # Keep the initial frication of zara but avoid the following consonant.
                a-=240
                b-=720
            width=(b-a)/16
            diff=max(abs(u-v) for u,v in zip(t,q))/16
            if diff>=125:flags[sid].append(f"{what} timing sources differ by {round(diff)} ms")
            if width<220:flags[sid].append(f"short {what} ({round(width)} ms)")
            m[what]=[a,b]
            audit.append(dict(clip=len(marks),id=sid,lang=r["lang"],family=r["family"],role=what,word=word,
                forced_start=t[0]/RATE,forced_end=t[1]/RATE,engine_start=q[0]/RATE,engine_end=q[1]/RATE,
                max_delta_ms=diff,start=a/RATE,end=b/RATE,duration_ms=width,priority=diff>=125 or width<220))
        # Shared Hindi boundaries use the same estimate. If there is any overlap, split it equally.
        left,right=sorted([m['target'],m['filler']])
        if left[1]>right[0]:
            left[1]=right[0]=(left[1]+right[0])//2
            for j in (-1,-2):
                aa,bb=m[audit[j]["role"]]
                audit[j].update(start=aa/RATE,end=bb/RATE,duration_ms=(bb-aa)/16)
        check(0<=left[0]<left[1]<=right[0]<right[1]<=len(x),"Invalid span")
        check(min(b-a for a,b in [left,right])*9//10>=1920,"Short window "+sid)
        for a,b in [left,right]:check(np.std(x[a:b])>.01,"Silent interval")
    check(len(marks)==48 and len(audit)==96,"Wrong counts")
    write(W/"spans.auto.json",enc(marks))
    write(A/"flags.json",enc(flags))
    table(W/"span-audit.tsv",audit)
    print("Clips",len(marks),"priority",sum(bool(v) for v in flags.values()))
    for lang in ("en","hi"):
        for k in ("target","filler"):
            group=[r for r in audit if r['lang']==lang and r['role']==k]
            print(lang,k,"duration ms",np.round(np.percentile([r['duration_ms'] for r in group],[0,50,100])),"delta ms",np.round(np.percentile([r['max_delta_ms'] for r in group],[0,50,100])))
    for r in audit:
        if r["priority"]: print(r["clip"],r["word"],r["role"],r["max_delta_ms"],r["duration_ms"])
if __name__=="__main__":main()
