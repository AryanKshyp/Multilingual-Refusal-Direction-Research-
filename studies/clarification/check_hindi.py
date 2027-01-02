"""Read Piper's VITS duration output as an independent timing reference, offline.
Only the in-memory ONNX graph exposes one additional output. No model file or waveform is overwritten.
"""
from common import *
import numpy as np, math
import onnxruntime as ort
from piper import PiperVoice
from piper.config import PiperConfig
from scipy.signal import resample_poly
from google.protobuf.internal.decoder import _DecodeVarint as decode
from google.protobuf.internal.encoder import _VarintBytes as vb

def expose_duration(data):
    def binary(field,value):return vb(8*field+2)+vb(len(value))+value
    # ModelProto.graph = 7, GraphProto.output = 12. Type float32 tensor, rank three.
    tensor=b'\x08\x01'+binary(2,b'\x0a\x00'*3)
    extra=binary(12,binary(1,b"/Ceil_output_0")+binary(2,binary(1,tensor)))
    i=0
    while i<len(data):
        tag,i=decode(data,i)
        if tag==58:
            length,j=decode(data,i)
            return data[:i]+vb(length+len(extra))+data[j:j+length]+extra+data[j+length:]
        if tag%8==0:_,i=decode(data,i)
        elif tag%8==2:
            length,i=decode(data,i); i+=length
        else: raise ValueError(tag)
    raise ValueError("Missing graph")

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("model",type=Path,help="Local Piper ONNX with adjacent JSON")
model=parser.parse_args().model
check(digest(model)==load(W/"synthesis.json")["voice_hash"],"Piper digest mismatch")
ort.set_seed(17)
options=ort.SessionOptions()
options.intra_op_num_threads=4
session=ort.InferenceSession(expose_duration(model.read_bytes()),sess_options=options,providers=["CPUExecutionProvider"])
voice=PiperVoice(config=PiperConfig.from_dict(load(Path(str(model)+".json"))),session=session)
durations=[]
class Capture:
    def run(self,keys,args):
        result=session.run(keys,args)
        dur=result[-1].flatten()
        check(len(dur)==args["input"].size and int(sum(dur))*256==result[0].size,"Duration tensor mismatch")
        durations.append(dur)
        return result
voice.session=Capture()
meta=load(W/"parents.json"); out={}
for sid,s in design()[0].items():
    if s["lang"]!="hi":continue
    text=s["utterance"]
    durations.clear()
    buf=io.BytesIO()
    with wave.open(buf,"wb") as w:voice.synthesize_wav(text,w)
    x,sr=pcm(buf.getvalue());g=math.gcd(sr,RATE)
    x=resample_poly(x,RATE//g,sr//g)
    x=x*(.92/np.max(abs(x)))
    original=pcm((W/"parents"/(sid+".wav")).read_bytes())[0]
    corr=float(np.corrcoef(x,original)[0,1]) if len(x)==len(original) else -1
    allphones=voice.phonemize(text)
    check(len(durations)==len(allphones),"Chunk mismatch")
    frame=0;phones=[]
    for symbols,dur in zip(allphones,durations):
        n=2;cum=np.r_[0,np.cumsum(dur)]
        for symbol in symbols:
            if symbol not in voice.config.phoneme_id_map:continue
            length=len(voice.config.phoneme_id_map[symbol])+1
            phones.append([symbol,round((frame+float(cum[n]))*256*RATE/sr),round((frame+float(cum[n+length]))*256*RATE/sr)])
            n+=length
        check(n+1==len(dur),"Wrong phoneme mapping")
        frame+=int(cum[-1])
    out[sid]=dict(exact=sha(wav(x))==meta[sid],corr=corr,phones=phones)
    write(W/"alignment"/"hindi.json",enc(out))
    print(sid,round(corr,6),out[sid]["exact"],"".join(t[0] for t in phones),flush=True)
