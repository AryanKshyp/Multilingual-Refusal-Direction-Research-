"""Build complete parent utterances. Isolate eSpeak NG and Piper native libraries."""
import argparse,base64,ctypes as c,io,math,subprocess,sys,wave
from importlib.metadata import version
from common import *

REV="b35e8d70c72a6e090b48d2886a80bce91d8a9593"
VOICE="hi_IN-priyamvada-medium.onnx"
SUB="hi/hi_IN/priyamvada/medium"

class English:
    def __init__(self):
        import espeakng_loader as loader
        lib=self.lib=c.CDLL(loader.get_library_path())
        self.rate=lib.espeak_Initialize(2,0,loader.get_data_path().encode(),0x8000)
        check(self.rate>0,"eSpeak initialization failed")
        self.parts=[]
        @c.CFUNCTYPE(c.c_int,c.c_void_p,c.c_int,c.c_void_p)
        def callback(buf,n,events):
            if buf and n>0: self.parts.append(c.string_at(buf,2*n))
            return 0
        self.callback=callback
        lib.espeak_SetSynthCallback(callback)
        lib.espeak_Synth.argtypes=[c.c_char_p,c.c_size_t,c.c_uint,c.c_int,c.c_uint,c.c_uint,c.c_void_p,c.c_void_p]
        check(not lib.espeak_SetVoiceByName(b"en-us") and not lib.espeak_SetParameter(1,150,0),"Voice or speed failed")

    def __call__(self,text):
        import numpy as np
        raw=text.encode()
        self.parts.clear()
        check(not self.lib.espeak_Synth(raw,len(raw)+1,0,1,0,0x1001,None,None),"eSpeak failed")
        return np.frombuffer(b"".join(self.parts),dtype="<i2").astype(float)/32768,self.rate

def hindi(model):
    import onnxruntime as ort
    from piper import PiperVoice
    ort.set_seed(17)
    voice=PiperVoice.load(str(model))
    def render(text):
        b=io.BytesIO()
        with wave.open(b,"wb") as f: voice.synthesize_wav(text,f)
        return pcm(b.getvalue())
    return render

def render(lang,model):
    import numpy as np
    from scipy.signal import resample_poly
    voice=English() if lang=="en" else hindi(model)
    for sid,s in design()[0].items():
        if s["lang"]!=lang: continue
        x,sr=voice(s["utterance"])
        g=math.gcd(sr,RATE)
        x=resample_poly(x,RATE//g,sr//g)
        check(x.any() and np.isfinite(x).all(),"Invalid synthesis")
        x=x*(.92/np.max(abs(x)))
        write(W/"parents"/(sid+".wav"),wav(x))

def editor():
    scripts,rows=design()
    names={(r["script_id"],r["condition"]):r["mask_word"] for r in rows}
    todo=[]
    parents={}
    for sid,s in scripts.items():
        b=(W/"parents"/(sid+".wav")).read_bytes()
        x,sr=pcm(b)
        check(sr==RATE,"Invalid rate")
        parents[sid]=sha(b)
        if (sid,"K") in names:
            todo.append(dict(id=sid,lang=s["lang"],text=s["utterance"],target=names[sid,"K"],
                filler=names[sid,"F"],sha256=sha(b),audio=base64.b64encode(b).decode()))
    check(len(todo)==48,"Missing correction")
    write(W/"parents.json",enc(parents))
    html=(ROOT/"mark.html").read_text(encoding="utf-8-sig")
    write(W/"mark-spans.html",html.replace("/*PAYLOAD*/[]",enc(todo).replace("<","\\u003c")))
    print("Open",W/"mark-spans.html","in your browser. Mark 48 pairs and export spans.json.")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--piper",type=Path,help="Existing Priyamvada ONNX path with adjacent .json")
    ap.add_argument("--worker",choices=["hi","en"],help=argparse.SUPPRESS)
    a=ap.parse_args()
    if a.worker: return render(a.worker,a.piper)
    if a.piper: model=a.piper.absolute()  # Keep snapshot symlinks adjacent to their .json sidecars
    else:
        from huggingface_hub import snapshot_download
        folder=snapshot_download("rhasspy/piper-voices",revision=REV,allow_patterns=[SUB+"/*"],cache_dir=W/"hf")
        model=Path(folder)/SUB/VOICE
    check(digest(model)=="aa63bcf2cd493b55a450f280e23cf77f03afc9af7015e6e5acd43b652f166c88","Expected pinned Priyamvada weights")
    meta=dict(voice=VOICE,voice_hash=digest(model),config_hash=digest(Path(str(model)+".json")),
              speed=150,en="en-us",seed=17,design=digest(D/"scripts.jsonl"),code=digest(Path(__file__)),
              versions={k:version(k) for k in ("piper-tts","onnxruntime","espeakng-loader","numpy","scipy")})
    lock(W/"synthesis.json",meta)
    if not (W/"parents.json").exists():
        for lang in ("en","hi"):
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--worker",lang,"--piper",str(model)],check=True)
    else:
        for sid,h in load(W/"parents.json").items():
            check(digest(W/"parents"/(sid+".wav"))==h,"Parent changed")
    editor()

if __name__=="__main__": main()
