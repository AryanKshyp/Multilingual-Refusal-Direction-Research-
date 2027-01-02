"""Local construction only: teacher-force known scripts, never route by these times."""
import argparse, os, re, time
from common import *
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HOME=str(W/"hf"),HF_HUB_DISABLE_TELEMETRY="1",TOKENIZERS_PARALLELISM="false")
import numpy as np

def main(folder):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from confidence import REV,WEIGHTS
    torch.set_num_threads(4)
    check(digest(folder/"model.safetensors")==WEIGHTS,"Whisper pin mismatch")
    processor=WhisperProcessor.from_pretrained(folder,local_files_only=True)
    model=WhisperForConditionalGeneration.from_pretrained(folder,local_files_only=True,dtype=torch.float32,
        use_safetensors=True,attn_implementation="eager").eval()
    # Encoder attentions are unused. SDPA avoids materialising the T x T attention outputs.
    import copy
    enc_config=copy.deepcopy(model.model.encoder.config)
    enc_config._attn_implementation="sdpa"
    model.model.encoder.config=enc_config
    for layer in model.model.encoder.layers:layer.self_attn.config=enc_config
    tok=processor.tokenizer
    heads=model.generation_config.alignment_heads
    scripts,rows=design()
    parents=load(W/"parents.json")
    dest=W/"alignment"/"attention"
    dest.mkdir(parents=True,exist_ok=True)
    lock(dest/"settings.json",dict(model=REV,heads=heads,parents=digest(W/"parents.json"),scripts=digest(D/"scripts.jsonl")))
    start=time.monotonic()
    for j,r in enumerate([r for r in rows if r["condition"]=="K"],1):
        sid=r["script_id"]; s=scripts[sid]
        f=dest/(sid+".npz")
        if f.exists():continue
        b=(W/"parents"/(sid+".wav")).read_bytes()
        check(sha(b)==parents[sid],"Invalid audio")
        x,hz=pcm(b)
        prefix=[model.config.decoder_start_token_id]+[i for _,i in tok.get_decoder_prompt_ids(language=s['lang'],task="transcribe",no_timestamps=True)]
        utter=" "+s['utterance']
        parts=re.findall(r"\s*\S+",utter)
        ids=[]; offsets=[]
        for part in parts:
            offsets.append(len(ids));ids.extend(tok.encode(part,add_special_tokens=False))
        check(tok.decode(ids,clean_up_tokenization_spaces=False)==utter,"Text reconstruction "+sid)
        offsets.append(len(ids))
        inputs=processor(audio=x.astype("float32"),sampling_rate=hz,return_tensors="pt").input_features
        with torch.inference_mode():
            encoded=model.model.encoder(inputs,return_dict=True)
            outputs=model.model.decoder(input_ids=torch.tensor([prefix+ids+[tok.eos_token_id]]),
                 encoder_hidden_states=encoded.last_hidden_state,output_attentions=True,use_cache=False,return_dict=True)
            a=torch.stack([outputs.cross_attentions[l][0,h,:,:len(x)//320] for l,h in heads]).numpy()
        np.savez_compressed(f,weights=a,prefix=len(prefix),tokens=ids,offsets=offsets,words=[p.strip() for p in parts],sha=sha(b))
        print(j,sid,s['lang'],a.shape,round(time.monotonic()-start,1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("snapshot",type=Path)
    main(p.parse_args().snapshot)
