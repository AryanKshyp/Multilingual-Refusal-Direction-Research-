"""Build the standalone pre-filled review page, leaving spans.json and audio alone."""
from common import *
import base64
from mask import mix
import numpy as np
A=W/"alignment"
def build(join_id=None):
    scripts,rows=design()
    spans=load(W/"spans.auto.json")
    flags=load(A/"flags.json")
    check(len(spans)==len(flags)==48,"Incomplete inputs")
    names={(r["script_id"],r["condition"]):r["mask_word"] for r in rows}
    todo=[]
    for sid,s in scripts.items():
        if (sid,"K") not in names:continue
        b=(W/"parents"/(sid+".wav")).read_bytes()
        x,sr=pcm(b);m=spans[sid]
        check(sha(b)==m["sha256"] and sr==RATE,"Wrong waveform")
        # Structural checks from mask.py. Do not produce any masked recordings.
        left,right=sorted([m["target"],m["filler"]])
        check(left[1]<=right[0],"Overlapping intervals")
        width=min(5120,9*min(q-p for p,q in (left,right))//10)
        check(width>=1920,"Window too short")
        for start,end in (left,right):
            a=(start+end-width)//2
            check(0<=start<=a<a+width<=end<=len(x) and np.std(x[a:a+width])>.001,"Bad interval")
        todo.append(dict(id=sid,lang=s["lang"],text=s["utterance"],target=names[sid,"K"],
                filler=names[sid,"F"],sha256=sha(b),audio=base64.b64encode(b).decode()))
    check(len(todo)==48,"Missing audio")
    if join_id:
        check(join_id in spans and spans[join_id]["filler"][1]==spans[join_id]["target"][0],"Expected a touching filler and target")
        flags={k:(["Check the shared edge in context."] if k==join_id else []) for k in spans}
        decisions={k:("Check join" if k==join_id else "Draft") for k in spans}
    html=(ROOT/("check-template.html" if join_id else "review-spans-template.html")).read_text(encoding="utf-8-sig")
    for marker,obj in (("/*PAYLOAD*/[]",todo),("/*DRAFTS*/{}",spans),("/*FLAGS*/{}",flags)):
        check(html.count(marker)==1,"Template mismatch")
        html=html.replace(marker,enc(obj).replace("<","\\u003c"))
    if join_id:
        write(W/"check-boundaries.html",html.replace("/*STATUS*/{}",enc(decisions)))
        return
    # Keep the original blank editor available for a fully manual pass.
    old=W/"mark-spans.html"
    if old.exists() and not (W/"mark-spans-blank.html").exists():
        write(W/"mark-spans-blank.html",old.read_bytes())
    write(W/"review-spans.html",html)
    write(old,html)
    print(len(todo),"waveforms and",2*len(todo),"compatible spans. No production masks written.")
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--join-id",help="Optional single shared edge to inspect in a separate page")
    build(p.parse_args().join_id)
