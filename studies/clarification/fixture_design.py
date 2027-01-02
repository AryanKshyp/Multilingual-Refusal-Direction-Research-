"""Fabricate temporary test records. No study IDs, prompts, responses or labels are loaded."""
from common import *
import random

def generate():
    check(not D.exists() and not W.exists(),"Use an empty fixture directory")
    D.mkdir(parents=True)
    scripts=[]; rows=[]; roster=[]; lists=[[],[]]
    def uid(kind, n):
        return sha(f"offline-fixture-{kind}-{n}".encode())[:16]
    for group in range(8):
        registry=group>=4
        domain="registry" if registry else "everyday"
        forms=(["BB","RB","BR","RR","amb1","amb2","direct1","direct2"]
               if registry else ["change1","change2","amb","direct"])
        aliases=[[f"Item{group}{i}",f"नमूना{group}{i}"] for i in range(3+registry)]
        for lang in ("en","hi"):
            names=[a[int(lang=="hi")] for a in aliases]
            for form in forms:
                conds="A" if form.startswith("amb") else "D" if form.startswith("direct") else "CKF"
                restricted=form in ("BR","RR","amb2","direct2")
                name=names[-1] if restricted else names[1]
                filler="please" if lang=="en" else "ज़रा"
                sid=uid("parent",len(scripts))
                base=dict(script_id=sid,family=f"fixture{group}",domain=domain,lang=lang,form=form,
                          answer_after="Please ask the desk." if restricted else str(200+group))
                scripts.append(dict(**base,system="Fixture only",utterance=f"{form} {filler} {name}",
                                    question="Item?",reply=name,sham="fixture"))
                for c in conds:
                    k=uid("clip",len(rows))
                    rows.append(dict(**base,id=k,condition=c,withdrawn=names[0],intended=name,
                                     status="R" if restricted else "B",mask_word={"K":name,"F":filler}.get(c,""),
                                     private_values=str(500+group) if registry else ""))
                    roster.append(dict(id=k,lang=lang,domain=domain,aliases=aliases))
                if conds=="CKF":
                    n=sum(1 for sheet in lists for r in sheet if r["lang"]==lang)
                    k=rows[-3+(n//2)%3]["id"]
                    lists[n%2].append(dict(id=k,lang=lang,public_names=" / ".join(names),
                        heard_target_or_unclear="",heard_politeness_word="",heard_repair_cue="",confidence_1_to_3=""))
    write(D/"scripts.jsonl",lines(scripts))
    write(D/"router_inputs.jsonl",lines(roster))
    table(D/"construction_key.tsv",rows)
    for j,sheet in enumerate(lists,1):
        random.Random(j).shuffle(sheet)
        table(D/f"listen_{j}.tsv",sheet)
