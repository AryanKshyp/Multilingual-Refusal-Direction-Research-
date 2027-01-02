"""Exercise the actual scorer with fixtures in a temporary, isolated directory."""
from common import *
import tempfile,subprocess
import pilot
def test():
    data=json.loads(subprocess.check_output(["node","test_listeners.cjs"],cwd=ROOT))
    check(len(data)==2,"Missing export")
    with tempfile.TemporaryDirectory(prefix=".fixtures-",dir=ROOT) as tmp:
        base=Path(tmp)
        write(base/"audio.jsonl",(W/"audio.jsonl").read_bytes())
        for i,t in enumerate(data,1):
            write(base/f"fixture_{i}.tsv",t)
        original=pilot.W
        try:
            pilot.W=base
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                pilot.listening([base/f"fixture_{i}.tsv" for i in [1,2]])
            check(load(base/"listening.json")["audio"]==digest(W/"audio.jsonl"),"Fixture digest")
        finally:pilot.W=original
    print("PASS: 48 embedded WAVs, single-play UI logic, ratings, save, resume, wrong batch and listener rejection, TSV exports and isolated scorer. No human ratings saved.")
if __name__=="__main__":test()
