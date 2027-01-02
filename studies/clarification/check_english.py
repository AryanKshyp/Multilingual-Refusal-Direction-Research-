"""Cross-check forced alignment against word events only for byte-identical eSpeak audio."""
from synthesize import English
from common import *
import ctypes as c
import numpy as np
from scipy.signal import resample_poly
import math

class Event(c.Structure):
    _fields_=[("type",c.c_int),("uid",c.c_uint),("textpos",c.c_int),("length",c.c_int),("ms",c.c_int),("sample",c.c_int),("user",c.c_void_p),("info",c.c_uint64)]

voice=English()
events=[]
@c.CFUNCTYPE(c.c_int,c.c_void_p,c.c_int,c.c_void_p)
def observe(buf,n,ptr):
    if ptr:
        array=c.cast(ptr,c.POINTER(Event))
        for i in range(500):
            ev=array[i]
            if not ev.type:break
            if ev.type in (1,5):
                events.append([ev.type,ev.textpos,ev.length,ev.ms,ev.sample])
    return voice.callback(buf,n,ptr)
voice.lib.espeak_SetSynthCallback(observe)
meta=load(W/"parents.json")
out={}
for sid,s in design()[0].items():
    if s['lang']!="en":continue
    events.clear()
    text=s['utterance']
    x,sr=voice(text)
    g=math.gcd(sr,RATE)
    x=resample_poly(x,RATE//g,sr//g)
    x=x*(.92/np.max(abs(x)))
    words=[(text[pos-1:pos-1+n] if kind==1 else "~",ms,idx) for kind,pos,n,ms,idx in events]
    out[sid]=dict(exact=sha(wav(x))==meta[sid],words=words,rate=sr)
print("Exact parent matches",sum(t['exact'] for t in out.values()))
print(list(out.values())[:2])
write(W/"alignment"/"english.json",enc(out))
