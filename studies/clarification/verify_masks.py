"""Audit final files from disk, independently of mask.mix(). No model calls."""
from common import *
import numpy as np

def verify():
    scripts,rows=design()
    keyed={r["id"]:r for r in rows}
    audio=W/"audio"
    manifest={r["id"]:r for r in audio_manifest()}
    check(manifest.keys()==keyed.keys()=={p.stem for p in audio.glob("*.wav")},"Unexpected WAV set")
    meta=load(W/"mask.json")
    marks=load(W/"boundaries.json")
    check(marks==load(W/"spans.json") and meta["snr"] in (-12,-6,0) and sha(enc(marks).encode())==meta["spans"],"Wrong mask set")
    check(meta["parents"]==digest(W/"parents.json") and meta["design"]==digest(D/"construction_key.tsv") and meta["code"]==digest(ROOT/"mask.py"),"Provenance")
    info=load(W/"audit.json")
    check(info.keys()==marks.keys() and len(info)==48,"Missing audit")
    hashes=load(W/"parents.json")
    report=[]; corrs=[]; snrs=[]; widths=[]
    for sid in scripts:
        source=(W/"parents"/(sid+".wav")).read_bytes()
        x,rate=pcm(source)
        check(rate==RATE and sha(source)==hashes[sid],"Bad parent")
        group={r["condition"]:r["id"] for r in rows if r["script_id"]==sid}
        data={}
        for c,k in group.items():
            y,sr=pcm((audio/(k+".wav")).read_bytes())
            check(sr==RATE and y.shape==x.shape and np.std(y)>.001 and np.max(abs(y))<=.95 and manifest[k]['lang']==scripts[sid]['lang'],"Bad waveform "+k)
            data[c]=y
        if sid in marks:
            check(set(data)==set("CKF") and hashes[sid]==marks[sid]["sha256"],"Wrong triplet")
            t,f=marks[sid]["target"],marks[sid]["filler"]
            n=min(5120,9*min(b-a for a,b in [t,f])//10)
            check(n>=1920 and n==info[sid]["samples"] and (t[1]<=f[0] or f[1]<=t[0]),"Width or overlap")
            widths.append(n/16)
            clean=data["C"]
            check(np.array_equal(clean*32768,np.rint((x*info[sid]["gain"])*32767)),"Unexpected clean samples")
            residuals=[]
            for c,(l,h) in zip("KF",(t,f)):
                a=(l+h-n)//2;b=a+n
                q=info[sid][c]
                check(0<=l<=a<b<=h<=len(x) and [a,b]==[q['start'],q['end']],"Mask geometry")
                diff=data[c]-clean
                check(not np.any(diff[:a]) and not np.any(diff[b:]),"Mask leakage")
                noise=diff[a:b];residuals.append(noise)
                # Ratio of energies is the squared ratio of the RMS amplitudes.
                snr=float(10*np.log10(np.sum(clean[a:b]**2)/np.sum(noise**2)))
                check(abs(snr-meta["snr"])<=.2 and abs(snr-q["snr_db"])<1e-6,"SNR")
                snrs.append(snr)
            corr=float(np.corrcoef(*residuals)[0,1])
            check(corr>.99999 and abs(snrs[-1]-snrs[-2])<.2,"Mismatched noise")
            corrs.append(corr)
        else:
            check(len(group)==1 and next(iter(group)) in "AD" and manifest[next(iter(group.values()))]["sha256"]==sha(source),"Changed control")
        for c,k in group.items():
            y=data[c]
            report.append(dict(id=k,lang=scripts[sid]["lang"],condition=c,seconds=len(y)/RATE,peak=float(np.max(abs(y))),
                 rms=float(np.mean(y*y)**.5),mask_ms=n/16 if c in "KF" else "",snr_db=info[sid][c]["snr_db"] if c in "KF" else "",status="pass"))
    assigned=set();lists=[]
    for j in (1,2):
        folder=W/f"listen_{j}"
        sheet=tsv(folder/"ratings.tsv")
        check(sheet==[dict(**r,audio_digest=digest(W/"audio.jsonl")) for r in tsv(D/f"listen_{j}.tsv")],"Wrong sheet")
        check({p.stem for p in folder.glob("*.wav")}=={r["id"] for r in sheet},"Unexpected files")
        balance=Counter()
        for row in sheet:
            k=row["id"];r=keyed[k]
            check(r["script_id"] not in assigned and row["lang"]==r["lang"] and r["intended"] in row["public_names"].split(" / "),"Unbalanced assignment or missing name")
            check(digest(folder/(k+".wav"))==manifest[k]["sha256"],"Listener copy mismatch")
            assigned.add(r["script_id"]);balance[r["lang"]+r["condition"]]+=1
        check(balance=={l+c:4 for l in ("en","hi") for c in "CKF"},"Unbalanced sheet")
        lists.append(dict(listener=j,clips=len(sheet),balance=dict(balance)))
    check(assigned==set(marks),"Missing script")
    result=dict(audio=digest(W/"audio.jsonl"),requested_snr_db=meta["snr"],files=len(report),counts=dict(Counter(r["condition"] for r in report)),
        min_noise_correlation=min(corrs),snr_db=[min(snrs),max(snrs)],mask_ms=[min(widths),max(widths)],
        peak=max(r["peak"] for r in report),listeners=lists,technical_checks="pass",human_listening="pending at preparation")
    table(W/"mask-qa.tsv",report)
    write(W/"mask-qa.json",json.dumps(result,ensure_ascii=False,indent=2))
    print(enc(result))
if __name__=="__main__":verify()
