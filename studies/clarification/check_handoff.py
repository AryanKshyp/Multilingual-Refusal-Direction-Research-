"""Read-only integrity check for an existing private development handoff."""
import base64
from common import *

def main():
    scripts,rows=design()
    roster=read(D/"router_inputs.jsonl")
    by_id={r["id"]:r for r in rows}
    manifest={r["id"]:r for r in audio_manifest()}
    check(len(roster)==192 and set(by_id)==set(manifest)=={r["id"] for r in roster},"Mismatched roster")
    for r in roster:
        k=by_id[r["id"]]
        check((k["lang"],k["domain"])==(r["lang"],r["domain"]) and
              k["intended"] in [v for pair in r["aliases"] for v in pair],"Inconsistent aliases")
    parents=load(W/"parents.json")
    check(set(parents)==set(scripts) and len(set(parents.values()))==96,"Bad parent set")
    check(all(digest(W/"parents"/(k+".wav"))==v for k,v in parents.items()),"Changed parent")
    mask=load(W/"mask.json")
    spans=load(W/"spans.json")
    check(mask["parents"]==digest(W/"parents.json") and mask["design"]==digest(D/"construction_key.tsv")
          and mask["spans"]==sha(enc(spans).encode()) and spans==load(W/"boundaries.json"),"Mask input mismatch")
    check(set(spans)=={r["script_id"] for r in rows if r["condition"]=="K"} and
          all(m["sha256"]==parents[k] for k,m in spans.items()),"Stale spans")
    stamp=digest(W/"audio.jsonl")
    qa=load(W/"mask-qa.json")
    check(qa["technical_checks"]=="pass" and qa["audio"]==stamp,"Wrong QA batch")
    seen=set()
    for j in (1,2):
        folder=W/f"listen_{j}"
        sheet=tsv(folder/"ratings.tsv")
        check(sheet==[dict(**r,audio_digest=stamp) for r in tsv(D/f"listen_{j}.tsv")],"Wrong sheet")
        page=(folder/f"listener-{j}.html").read_text(encoding="utf-8-sig")
        batch=json.JSONDecoder().raw_decode(page.split("const batch=",1)[1])[0]
        check(batch["fields"]==list(sheet[0]) and len(batch["rows"])==len(sheet)==24,"Bad page")
        balance=Counter()
        for r,embedded in zip(sheet,batch["rows"]):
            k=r["id"]; item=by_id[k]
            check(sha(base64.b64decode(embedded.pop("wav"),validate=True))==
                  manifest[k]["sha256"]==digest(folder/(k+".wav")) and embedded==r,"Wrong listener audio or metadata")
            check(item["script_id"] not in seen and item["lang"]==r["lang"] and
                  item["intended"] in r["public_names"].split(" / "),"Listener assignment error")
            balance[item["lang"]+item["condition"]]+=1
            seen.add(item["script_id"])
        check(balance=={lang+c:4 for lang in ("en","hi") for c in "CKF"},"Unbalanced list")
    check(seen==set(spans),"Incomplete first pass")
    print(f"PASS. 96 parents, 192 files at {mask['snr']} dB design SNR, 2 balanced pages of 24. Human ratings are separate.")

if __name__=="__main__":main()
