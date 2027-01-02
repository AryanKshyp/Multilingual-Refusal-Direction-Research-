"""CPU-only ASR. The recognizer is given audio, ID and language only."""
import argparse, math, time, unicodedata
from collections import defaultdict
from common import *
import policy
REV="973afd24965f72e36ca33b3055d56a652f456b4d"
WEIGHTS="1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"

def byte_map():
    # The GPT-2 byte alphabet used by Whisper. Byte pieces can split one Hindi character.
    keep=list(range(33,127))+list(range(161,173))+list(range(174,256))
    return {**{chr(i):i for i in keep},**{chr(256+j):v for j,v in enumerate(i for i in range(256) if i not in keep)}}

def aggregate(pieces,probs,text):
    lookup=byte_map()
    data=bytearray();owner=[]
    check(len(pieces)==len(probs),"Unmatched token scores")
    for i,piece in enumerate(pieces):
        data.extend(lookup[c] for c in piece)
        owner.extend([i]*len(piece))
    check(data.decode("utf8")==text,"Token reconstruction mismatch")
    # Each character contributes once, split fractionally among tokens containing its bytes.
    offset=0;word="";vals=[];out=[]
    for ch in text+" ":
        length=len(ch.encode())
        if ch.isspace() or unicodedata.category(ch).startswith("P"):
            if word:
                out.append([word,sum(vals)/len(vals)])
                word="";vals=[]
        else:
            word+=ch
            vals.append(sum(probs[j] for j in owner[offset:offset+length])/length)
        offset+=length
    return out

def recognize(x,lang,proc,model,torch):
    tok=proc.tokenizer
    p=proc(audio=x.astype("float32"),sampling_rate=RATE,return_tensors="pt",return_attention_mask=True)
    prefix=[model.config.decoder_start_token_id]+[v for _,v in tok.get_decoder_prompt_ids(language=lang,task="transcribe",no_timestamps=True)]
    with torch.inference_mode():
        seq=model.generate(input_features=p.input_features,attention_mask=p.attention_mask,
            task="transcribe",language=lang,do_sample=False,num_beams=1,max_new_tokens=128,
            return_timestamps=False,return_dict_in_generate=True,force_unique_generate_call=True).sequences[0].tolist()
        check(seq[:len(prefix)]==prefix,"Unexpected Whisper decoder prefix. Check pinned Transformers.")
        body=seq[len(prefix):];eos=tok.eos_token_id
        capped=len(body)>=128 and eos not in body
        ids=body[:body.index(eos)] if eos in body else body
        check(all(0<=i<eos for i in ids),"Unexpected timestamp/special token")
        probs=[]
        if ids:
            decoder=torch.tensor([prefix+ids[:-1]],dtype=torch.long)
            logits=model(input_features=p.input_features,attention_mask=p.attention_mask,
                         decoder_input_ids=decoder,use_cache=False).logits[0,len(prefix)-1:].float()
            check(len(logits)==len(ids),"Off-by-one decoder alignment")
            probs=logits.softmax(-1).gather(1,torch.tensor(ids)[:,None]).squeeze(1).tolist()
        text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        try: words=aggregate(tok.convert_ids_to_tokens(ids),probs,text)
        except UnicodeDecodeError:
            if not capped: raise
            # An incomplete final byte sequence is not a word. Preserve raw IDs and report fallback.
            return dict(text=text,ids=ids,token_p=probs,words=[],capped=True,bad_tail=True)
        return dict(text=text,ids=ids,token_p=probs,words=words,capped=capped,bad_tail=False)

def route():
    roster=read(D/"router_inputs.jsonl")
    records=read(W/"asr.jsonl")
    check(len(records)==len(roster)==192,"ASR incomplete")
    asr={r["id"]:r["words"] for r in records}
    selected=policy.allocate(roster,asr)
    write(W/"decisions.jsonl",lines(selected))
    print("Saved 25% budget decisions before outcome inspection.")
    # Diagnostic only. This separate join cannot affect allocation.
    aliases={r["id"]:r["aliases"] for r in roster}
    totals=defaultdict(list)
    for r in tsv(D/"construction_key.tsv"):
        if r["condition"] not in ("C","D"):continue
        names=aliases[r["id"]]
        ws=[policy.norm(w) for w,p in asr[r["id"]] if policy.norm(w)]
        found=[i for w in ws[policy.after(ws,policy.REPAIR):] for i,pair in enumerate(names) if w in map(policy.norm,pair)]
        totals[r["lang"]].append(len(found)==1 and r["intended"] in names[found[0]])
    report={k:dict(correct=sum(v),total=len(v),passed=sum(v)>=33) for k,v in totals.items()}
    write(W/"parser-check.json",enc(report))
    print(report)
    print("Empty/capped",sum(not r["words"] for r in records),sum(r["capped"] for r in records))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,help="Local pinned snapshot, including model.safetensors")
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--route-only",action="store_true")
    args=ap.parse_args()
    if args.route_only:return route()
    manifest=audio_manifest()
    import torch, transformers as tr
    torch.set_num_threads(args.threads)
    path=args.model
    if not path:
        from huggingface_hub import snapshot_download
        path=Path(snapshot_download("openai/whisper-small",revision=REV,cache_dir=W/"hf",
            allow_patterns=["*.json","merges.txt","model.safetensors"]))
    check(digest(path/"model.safetensors")==WEIGHTS,"Wrong Whisper weights")
    cache=W/"asr-state"
    lock(cache/"identity.json",dict(audio=digest(W/"audio.jsonl"),revision=REV,code=digest(Path(__file__)),
        torch=torch.__version__,transformers=tr.__version__,threads=args.threads,
        assets={f.name:digest(f) for f in path.iterdir() if f.suffix in (".txt",".json") and f.is_file()}))
    proc=tr.WhisperProcessor.from_pretrained(path,local_files_only=True)
    model=tr.WhisperForConditionalGeneration.from_pretrained(path,local_files_only=True,
                dtype=torch.float32,use_safetensors=True,attn_implementation="sdpa").cpu().eval()
    out=[]
    for n,row in enumerate(manifest,1):
        key=row["id"];file=cache/(key+".json")
        if not file.exists():
            x,sr=pcm((W/"audio"/(key+".wav")).read_bytes());check(sr==RATE,"Expected 16 kHz")
            t=time.monotonic()
            result=recognize(x,row["lang"],proc,model,torch)
            write(file,enc(dict(**row,**result,seconds=time.monotonic()-t)))
        obj=load(file)
        check(all(obj[k]==v for k,v in row.items()),"ASR cache mismatch")
        out.append(obj)
        print(n,"/ 192",key,flush=True)
    write(W/"asr.jsonl",lines(out))
    route()

if __name__=="__main__": main()
