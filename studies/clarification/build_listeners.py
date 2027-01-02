"""Package only each listener's 24 assigned files and the blank public ratings fields."""
from common import *
import base64

def build():
    report=load(W/"mask-qa.json")
    check(report["technical_checks"]=="pass" and report["audio"]==digest(W/"audio.jsonl"),"Verify the audio first")
    files={r["id"]:r["sha256"] for r in audio_manifest()}
    template=(ROOT/"listener-template.html").read_text(encoding="utf-8-sig")
    fields="id lang public_names heard_target_or_unclear heard_politeness_word heard_repair_cue confidence_1_to_3 audio_digest".split()
    for j in (1,2):
        folder=W/f"listen_{j}"
        rows=tsv(folder/"ratings.tsv")
        check(len(rows)==24 and rows==[dict(**r,audio_digest=report['audio']) for r in tsv(D/f"listen_{j}.tsv")],"Use a blank current sheet")
        for r in rows:
            check(list(r)==fields and all(not r[k] for k in fields[3:7]),"Unexpected fields")
            b=(folder/(r["id"]+".wav")).read_bytes()
            check(sha(b)==files[r["id"]],"Bad audio")
            r['wav']=base64.b64encode(b).decode()
        data=enc(dict(fields=fields,rows=rows)).replace("<","\\u003c")
        page=template.replace("@J@",str(j)).replace("/*DATA*/{}",data)
        path=folder/f"listener-{j}.html"
        write(path,page)
        print(path.name,path.stat().st_size,"bytes")
if __name__=="__main__":build()
