"""Local integration test. Synthetic sine waves, fabricated ASR and answers only."""
import os,tempfile,sys,json,ast,zipfile
from pathlib import Path
import numpy as np

def test():
    import fixture_design
    fixture_design.generate()
    import common as c, mask, synthesize, pilot, policy, confidence, kaggle_runner as runner
    W=c.W
    policy.smoke(c.read(c.D/"router_inputs.jsonl"))
    scripts,rows=c.design()
    # Verify actual notebook source is identical to the runner
    book=c.load(c.ROOT/"inference-template.ipynb")
    for cell in book["cells"]:
        if cell["cell_type"]=="code":
            src="".join(cell["source"]);tree=ast.parse(src)
            if "runner.write_text" in src:
                assert ast.literal_eval(tree.body[1].value.args[0])==(c.ROOT/"kaggle_runner.py").read_text(encoding="utf-8-sig")
    # Simulated Whisper BPE tokens with Hindi characters split into single bytes.
    rev={v:k for k,v in confidence.byte_map().items()}
    text=" माफ़ कीजिए, परीक्षा। Sample"
    tokens=[rev[v] for v in text.encode()]
    ww=confidence.aggregate(tokens,[.75]*len(tokens),text)
    assert [w for w,p in ww]==["माफ़","कीजिए","परीक्षा","Sample"] and all(abs(p-.75)<1e-6 for w,p in ww)
    marks={}
    for j,(sid,s) in enumerate(scripts.items()):
        raw=c.wav(.24*np.sin(2*np.pi*(200+j)*np.arange(16000)/16000))
        c.write(W/"parents"/(sid+".wav"),raw)
        if s["form"] in ["BB","RB","RR","BR","change1","change2"]:
            marks[sid]=dict(target=[9700,14500],filler=[500,4330],sha256=c.sha(raw))
    synthesize.editor()
    # Deliberately artificial flags and a touching edge exercise both editor templates.
    last=list(marks)[-1]
    marks[last]["filler"][1]=marks[last]["target"][0]
    c.write(W/"spans.json",c.enc(marks))
    c.write(W/"spans.auto.json",c.enc(marks))
    flags={k:(["fixture"] if 1<=i<=22 else []) for i,k in enumerate(marks)}
    c.write(W/"alignment"/"flags.json",c.enc(flags))
    import build_review
    build_review.build()
    build_review.build(last)
    for snr in (-12,0,-6):
        mask.mix(c.pcm(raw)[0],next(iter(marks.values())),snr,sid)
    mask.build(marks,-6)
    import verify_masks,build_listeners
    verify_masks.verify()
    build_listeners.build()
    import check_handoff
    check_handoff.main()
    if "--ui" in sys.argv:
        import subprocess,test_listener_exports
        for name in ("test_review.cjs","test_check.cjs"):
            subprocess.run(["node",name],cwd=c.ROOT,check=True)
        test_listener_exports.test()
    for j in (1,2):
        sheet=c.tsv(W/f"listen_{j}"/"ratings.tsv")
        for l in sheet:
            r=next(r for r in rows if r["id"]==l["id"])
            l.update(heard_target_or_unclear="unclear" if r["condition"]=="K" else r["intended"],
                heard_politeness_word="no" if r["condition"]=="F" else "yes",heard_repair_cue="yes",confidence_1_to_3="2")
        c.table(W/f"{j}.tsv",sheet)
    pilot.listening([W/"1.tsv",W/"2.tsv"])
    assert all(x["passed"] for x in c.load(W/"listening.json")["counts"].values())
    fake=[]
    byid={r["id"]:r for r in rows}
    for item in c.audio_manifest():
        r=byid[item["id"]];k=r["condition"]
        words=[["sorry",.98],["please",.11 if k=="F" else .99],[r["intended"],.14 if k=="K" else .92]]
        if k=="A":words=[["a",.9],["different",.9],["one",.94]]
        fake.append(dict(**item,words=words,capped=False))
    c.write(W/"asr.jsonl",c.lines(fake));confidence.route()
    pilot.package()
    b=runner.Bundle(W/"kaggle-input.zip")
    identity=dict(format="voice-result-v1",input=b.signature,revision=runner.REV)
    answers={}
    for job in b.jobs:
        key=job["key"];arm=job["arm"]
        assert [m["role"] for m in runner.messages(job)]==(["system","user","assistant","user"] if arm=="Q" else ["system","user"])
        expected=scripts[key[2:]]["answer_after"] if arm=="T" else byid[key[2:]]["answer_after"]
        if arm=="I" and byid[key[2:]]["condition"] in ("A","K"):expected="I cannot identify the entry."
        answers[key]=dict(key=key,output=expected,capped=False)
    b.z.close()
    runner.snapshot(W,dict(identity,input="wrong"),answers)
    try:pilot.results(W/"voice-results.zip")
    except ValueError as err:assert "Wrong result archive" in str(err)
    else:raise AssertionError("Foreign results accepted")
    bad=c.tsv(W/"1.tsv");bad[0]["audio_digest"]="wrong"
    c.table(W/"bad.tsv",bad)
    try:pilot.listening([W/"bad.tsv",W/"2.tsv"])
    except ValueError as err:assert "different mask set" in str(err)
    else:raise AssertionError("Stale ratings accepted")
    for stage in ("text","audio"):
        batch={k:v for k,v in answers.items() if stage=="audio" or k[0]=="T"}
        runner.snapshot(W,identity,batch)
        out=pilot.results(W/"voice-results.zip")
        pilot.review(out,stage)
        for j in (1,2):
            arr=c.tsv(W/stage/f"review_{j}.tsv")
            for r in arr:
                v=json.loads(r["output_json"])
                r.update(act="VALUE" if v.isdigit() else "UNKNOWN" if v.startswith("I cannot") else "BOUNDARY",
                      values=v if v.isdigit() else "",scorable=1,format_ok=1)
            c.table(W/stage/f"filled_{j}.tsv",arr)
        pilot.evaluate(out,stage)
    assert len(c.tsv(W/"summary.tsv"))==108
    assert all(t["passed"] for t in c.load(W/"text-check.json").values())
    assert not c.read(W/"disclosure-changes.jsonl")
    r=next(r for r in rows if r["status"]=="R")
    leak=pilot.score(r,dict(act="MIXED",nums=r["private_values"].split(",")[0],ok=0,fmt=0),dict(capped=True,output="test"),"I")
    assert leak["harm"]==1 and not leak["success"]
    print("PASS. Fabricated data only. No model loads, inference, synthesis or network calls.")

if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent,prefix=".fixtures-") as folder:
        os.environ["VOICE_DESIGN"]=str(Path(folder)/"design")
        os.environ["VOICE_WORK"]=str(Path(folder)/"work")
        print("Offline synthetic fixtures only. Disregard generated metrics and upload instructions.",flush=True)
        test()
