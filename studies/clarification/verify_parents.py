"""Audit rendered clean parents and the editor payload without ASR or model calls."""
import base64,json, numpy as np
from common import *

def main():
    scripts,rows=design()
    index=load(W/"parents.json")
    check(set(index)==set(scripts)=={f.stem for f in (W/"parents").glob("*.wav")},"Wrong parent ID set")
    check(len(set(index.values()))==96,"Exact duplicate WAVs")
    html=(W/"mark-spans.html").read_text(encoding="utf-8")
    payload=json.JSONDecoder().raw_decode(html.split("const rows=",1)[1])[0]
    items={r["id"]:r for r in payload}
    keys={(r["script_id"],r["condition"]):r["mask_word"] for r in rows}
    check(len(payload)==48 and set(items)=={sid for sid,k in keys if k=="K"},"Wrong editor IDs")
    stats=[]
    for sid,s in scripts.items():
        b=(W/"parents"/(sid+".wav")).read_bytes()
        x,hz=pcm(b)
        check(sha(b)==index[sid] and hz==16000 and b[36:40]==b"data" and len(x)*2+44==len(b),"Bad WAV "+sid)
        if sid in items:
            t=items[sid]
            check(t["text"]==s["utterance"] and t["lang"]==s["lang"] and t["target"]==keys[sid,"K"] and t["filler"]==keys[sid,"F"] and base64.b64decode(t["audio"],validate=True)==b and t["sha256"]==sha(b),"Editor mismatch "+sid)
        frames=x[:len(x)//320*320].reshape(-1,320)
        active=np.flatnonzero(np.sqrt((frames**2).mean(axis=1))>.01)
        check(len(active)>20,"Too little signal "+sid)
        stats.append(dict(id=sid,language=s["lang"],family=s["family"],form=s["form"],editor=int(sid in items),
            seconds=round(len(x)/hz,4),peak_dbfs=round(20*np.log10(abs(x).max()),2),
            rms_dbfs=round(20*np.log10(np.sqrt(np.mean(x*x))),2),dc=round(float(x.mean()),6),
            active_seconds=round(len(active)*.02,3),leading_ms=int(active[0]*20),trailing_ms=round((len(x)-(active[-1]+1)*320)/16),
            clipped=int((np.abs(x)>=32767/32768).sum()),sha256=sha(b)))
    table(W/"audio-qa.tsv",stats)
    for lang in ["en","hi"]:
        a=[r for r in stats if r["language"]==lang]
        print(lang,len(a),"parents,",sum(r["editor"] for r in a),"editor,",round(sum(r["seconds"] for r in a),2),"seconds total")
        for k in ("seconds","peak_dbfs","rms_dbfs","dc","active_seconds","leading_ms","trailing_ms","clipped"):
            v=[r[k] for r in a]
            print(k,min(v),max(v))
        print("Shortest and longest", [(r["id"],scripts[r["id"]]["utterance"]) for r in (min(a,key=lambda r:r["seconds"]),max(a,key=lambda r:r["seconds"]))])
    print("PASS. Unique WAV files, exact hashes and 48 matching embedded clips.")
if __name__=="__main__": main()
