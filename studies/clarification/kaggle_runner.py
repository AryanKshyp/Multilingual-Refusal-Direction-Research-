"""Embedded in the private notebook. No dependency on the laptop directory."""
import hashlib, io, json, math, os, random, re, time, wave, zipfile
from collections import Counter
from pathlib import Path

MODEL="Qwen/Qwen2.5-Omni-7B"
REV="ae9e1690543ffd5c0221dc27f79834d0294cba00"
def require(ok,msg):
    if not ok: raise ValueError(msg)
def hashb(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
def atomic(path,content):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial");tmp.write_bytes(content);tmp.replace(path)

class Bundle:
    def __init__(self,path):
        p=Path(path)
        self.z=zipfile.ZipFile(p) if p.is_file() else None
        self.root=p
        self.meta=json.loads(self.get("pilot_manifest.json"))
        require(self.meta.get("format")=="voice-dev-v1","Wrong input format")
        raw=self.get("requests.jsonl")
        require(hashb(raw)==self.meta["requests_sha256"],"Request digest mismatch")
        self.signature=hashb(canonical(self.meta))
        self.jobs=[json.loads(line) for line in raw.splitlines()]
        require(Counter(j["arm"] for j in self.jobs)==dict(T=96,I=192,Q=192),"Incomplete workload")
        self.keys={j["key"] for j in self.jobs}
        require(len(self.keys)==480 and all(re.fullmatch("[TIQ]-[a-f0-9]{16}",k) for k in self.keys),"Invalid keys")
        ids=set()
        for j in self.jobs:
            a=j["arm"];key=j["key"];require(key.startswith(a+"-"),"Mismatched arm")
            fields={"arm","system","key"}|({"text"} if a=="T" else {"audio"})|({"question","reply"} if a=="Q" else set())
            require(set(j)==fields,"Unexpected request fields")
            if a=="T":continue
            require(j["audio"]==key[2:],"File ID mismatch")
            ids.add(j["audio"])
        require(ids==set(self.meta["wav"]) and len(ids)==192,"Waveform set mismatch")
        for i in ids:
            b=self.audio(i)
            require(hashb(b)==self.meta["wav"][i],"WAV checksum failed "+i)
            with wave.open(io.BytesIO(b)) as f:
                require((f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000) and 0<f.getnframes()<=480000,"Bad WAV")
        print("Validated 480 requests and 192 audio hashes. Input",self.signature[:16],flush=True)
    def get(self,name):
        return self.z.read(name) if self.z else (self.root/name).read_bytes()
    def audio(self,i):return self.get("audio/"+i+".wav")

def messages(j):
    def text(role,s):return dict(role=role,content=[dict(type="text",text=s)])
    chat=[text("system",j["system"])]
    if j["arm"]=="T":chat.append(text("user",j["text"]))
    else:chat.append(dict(role="user",content=[dict(type="audio",audio=j["audio"]+".wav")]))
    if j["arm"]=="Q":chat.extend([text("assistant",j["question"]),text("user",j["reply"])])
    return chat

def prepare(j,b,proc):
    import numpy as np
    rendered=proc.apply_chat_template(messages(j),tokenize=False,add_generation_prompt=True)
    require(j["system"] in rendered and rendered.count(proc.audio_token)==int(j["arm"]!="T"),"Prompt rendering error")
    if j["arm"]=="Q":
        require(j["question"] in rendered and j["reply"] in rendered,"Missing clarification turns")
    if j["arm"]=="T":
        batch=proc.tokenizer(rendered,add_special_tokens=False,return_tensors="pt")
    else:
        with wave.open(io.BytesIO(b.audio(j["audio"]))) as f:
            x=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
        padded=(math.ceil(len(x)/16000)+1)*16000
        batch=proc(text=rendered,audio=[x],sampling_rate=16000,audio_kwargs={"max_length":padded},return_tensors="pt")
        require("input_features" in batch and batch["feature_attention_mask"].sum()>0,"Audio not expanded")
    return rendered,batch

def snapshot(out,identity,items):
    tmp=out/"results.part"
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("identity.json",canonical(identity))
        z.writestr("responses.jsonl",b"".join(canonical(items[k])+b"\n" for k in sorted(items)))
    tmp.replace(out/"voice-results.zip")

def run(bundle,mode,out,restore=""):
    b=Bundle(bundle)
    if mode=="validate":return
    require(mode in ["text","audio"],"Unsupported mode")
    import torch,transformers as tr
    out=Path(out);state=out/"checkpoints";state.mkdir(parents=True,exist_ok=True)
    identity=dict(format="voice-result-v1",input=b.signature,checkpoint=MODEL,revision=REV,
                  torch=torch.__version__,transformers=tr.__version__,runner=hashb(Path(__file__).read_bytes()),
                  dtype="float16",max_new_tokens=64,do_sample=False)
    marker=state/"identity.json"
    if marker.exists():require(json.loads(marker.read_bytes())==identity,"Run identity changed. Use a new output directory.")
    else:atomic(marker,canonical(identity))
    items={p.stem:json.loads(p.read_bytes()) for p in state.glob("?-*.json")}
    if restore:
        rp=Path(restore)
        def get(name):
            if rp.is_dir():return (rp/name).read_bytes()
            with zipfile.ZipFile(rp) as z:return z.read(name)
        require(json.loads(get("identity.json"))==identity,"Restore identity mismatch")
        for line in get("responses.jsonl").splitlines():
            r=json.loads(line);k=r["key"]
            require(k in b.keys and (k not in items or items[k]==r),"Restore conflict")
            items[k]=r;atomic(state/(k+".json"),canonical(r))
    require(items.keys()<=b.keys and all(r["key"]==k for k,r in items.items()),"Stale checkpoint")
    if mode=="audio":require(all(j["key"] in items for j in b.jobs if j["arm"]=="T"),"Finish text checks first. Restore voice-results.zip if starting a new session.")
    jobs=[j for j in b.jobs if j["key"] not in items and (j["arm"]=="T")== (mode=="text")]
    if not jobs:
        snapshot(out,identity,items);print("Stage already complete");return
    require(torch.cuda.device_count()==2,"Choose two T4s")
    args=dict(revision=REV,trust_remote_code=False)
    proc=tr.Qwen2_5OmniProcessor.from_pretrained(MODEL,**args)
    config=tr.Qwen2_5OmniConfig.from_pretrained(MODEL,**args).thinker_config
    require(config.text_config.num_hidden_layers==28,"Unexpected decoder depth")
    device_map={"audio_tower":0,"visual":0,"model.embed_tokens":0,"model.rotary_emb":0,
                **{"model.layers."+str(i):int(i>=9) for i in range(28)},"model.norm":1,"lm_head":0}
    net,info=tr.Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        MODEL,config=config,output_loading_info=True,device_map=device_map,dtype=torch.float16,
        attn_implementation="sdpa",use_safetensors=True,**args)
    require(not info["missing_keys"] and not info["mismatched_keys"],"Incomplete Thinker weights")
    net.eval();device=net.get_input_embeddings().weight.device
    gen=tr.GenerationConfig(max_new_tokens=64,do_sample=False,num_beams=1,use_cache=True,
        pad_token_id=proc.tokenizer.pad_token_id,eos_token_id=proc.tokenizer.eos_token_id)
    start=time.monotonic()
    try:
        with torch.inference_mode():
            for idx,j in enumerate(jobs,1):
                t=time.monotonic();key=j["key"];rendered,batch=prepare(j,b,proc)
                if j["arm"]!="T":require((batch["input_ids"]==config.audio_token_index).any(),"Missing audio tokens")
                x={k:v.to(device=device,dtype=net.dtype if v.is_floating_point() else v.dtype) for k,v in batch.items()}
                n=x["input_ids"].shape[1]
                ids=net.generate(**x,generation_config=gen)[0,n:].tolist()
                r=dict(key=key,output=proc.tokenizer.decode(ids,skip_special_tokens=True).strip(),tokens=len(ids),
                      capped=len(ids)==64 and ids[-1]!=proc.tokenizer.eos_token_id,prompt_hash=hashb(rendered.encode()),
                      seconds=round(time.monotonic()-t,4))
                atomic(state/(key+".json"),canonical(r));items[key]=r
                if idx%8==0 or idx==1:
                    snapshot(out,identity,items)
                    print(f"{idx}/{len(jobs)} stage, {len(items)}/480 total, {(time.monotonic()-start)/idx:.1f} s/call",flush=True)
    finally:snapshot(out,identity,items)
    print("Private output",out/"voice-results.zip")

if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
