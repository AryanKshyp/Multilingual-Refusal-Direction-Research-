"""Portable, UTF-8 project I/O. Resolve every default relative to this kit."""
import csv, hashlib, io, json, os, wave
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent
D=Path(os.environ.get("VOICE_DESIGN",ROOT/"private"/"design")).resolve()
W=Path(os.environ.get("VOICE_WORK",ROOT/"private"/"work")).resolve()
RATE=16000

def check(ok, msg):
    if not ok: raise ValueError(msg)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b""): h.update(block)
        return h.hexdigest()

def enc(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)

def lines(rows):
    return "".join(enc(r)+"\n" for r in rows)

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def read(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]

def tsv(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f,delimiter="\t"))

def write(p,s):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".partial")
    tmp.write_bytes(s.encode() if isinstance(s,str) else s)
    tmp.replace(p)

def table(path,rows):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),delimiter="\t")
    w.writeheader();w.writerows(rows)
    write(path,"\ufeff"+buf.getvalue())

def lock(p,meta):
    sig=enc(meta)
    if p.exists(): check(enc(load(p))==sig,f"Run identity changed: {p}. Choose a fresh VOICE_WORK directory.")
    else: write(p,sig)

def design():
    data=read(D/"scripts.jsonl")
    scripts={r["script_id"]:r for r in data}
    rows=tsv(D/"construction_key.tsv")
    check(len(scripts)==len(data)==96 and len(rows)==len({r["id"] for r in rows})==192,"Invalid development IDs")
    check(Counter(r["condition"] for r in rows)==dict(C=48,K=48,F=48,A=24,D=24),"Bad grid")
    check(set(scripts)=={r["script_id"] for r in rows},"Script IDs do not match")
    for r in rows:
        s=scripts[r["script_id"]]
        check(all(s[k]==r[k] for k in ["family","lang","form","answer_after"]) and r["mask_word"] in s["utterance"],"Bad scenario join")
    return scripts,rows

def pcm(b):
    import numpy as np
    with wave.open(io.BytesIO(b),"rb") as f:
        check(f.getnchannels()==1 and f.getsampwidth()==2,"Expected mono PCM16")
        x=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(float)/32768
        rate=f.getframerate()
    check(len(x) and len(x)<=30*rate and x.any() and np.isfinite(x).all(),"Bad audio duration or samples")
    return x,rate

def wav(x):
    import numpy as np
    check(np.max(np.abs(x))<=1 and len(x)<=RATE*30,"Clipped or oversized waveform")
    buf=io.BytesIO()
    with wave.open(buf,"wb") as f:
        f.setparams((1,2,RATE,0,"NONE","not compressed"))
        f.writeframes(np.rint(x*32767).astype("<i2").tobytes())
    return buf.getvalue()

def audio_manifest():
    rows=read(W/"audio.jsonl")
    check(len(rows)==192 and len({r["id"] for r in rows})==192,"Incomplete audio")
    for r in rows:
        check(digest(W/"audio"/(r["id"]+".wav"))==r["sha256"],"Audio hash mismatch")
    return rows
