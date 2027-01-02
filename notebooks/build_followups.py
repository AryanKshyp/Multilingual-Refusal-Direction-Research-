"""Generate private Kaggle submission folders offline. Never submits a job."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = {"audit3": "Speech correction audit 3B", "audit7": "Speech correction audit 7B",
        "length7": "Speech length check 7B"}


def build(job, base):
    title = JOBS[job]
    file = "Colab_Geometry_3B" if job == "audit3" else "Kaggle_Steering_7B"
    doc = json.loads((HERE / (file + ".ipynb")).read_text(encoding="utf8"))
    cells = doc["cells"][:8]
    cells[0]["source"] = [f"# {title}\nPrivate outputs only. GPU T4 x2, Internet enabled. "
                          "Do not publish the logs, audio, responses, or private checkpoints."]
    config = "".join(cells[1]["source"]).splitlines(keepends=True)
    for k, value in (("JOB", repr(job)), ("RUN_ID", repr(job + "-v1")),
                     ("SAVE_KAGGLE_PRIVATE_STATE", "True")):
        i, = [i for i, line in enumerate(config) if line.startswith(k + " =")]
        config[i] = k + " = " + value + "\n"
    cells[1]["source"] = config + ["\nassert KAGGLE and PRIVATE.parent == PUBLIC\n"]
    setup = "".join(cells[5]["source"])
    if job == "audit7":
        setup = setup.replace('"espeakng-loader==0.2.4",env=env)',
                              '"espeakng-loader==0.2.4","piper-tts==1.3.0","onnxruntime==1.23.2",env=env)')
        assert "piper-tts" in setup
    cells[5]["source"] = setup.splitlines(keepends=True)
    cells[6]["source"] = ["## Private experiment\nKeep the complete private output for verification."]
    runner = (HERE / "followup.py").read_text(encoding="utf8")
    compile(runner, "followup.py", "exec")
    cells[7]["source"] = ["runner = " + repr(runner) + "\n", 'run("-c",runner,ROOT,JOB,dual)\n',
                          'assert (PUBLIC/(JOB+"-summary.json")).is_file()\n']
    doc["cells"] = cells
    for c in cells:
        if c["cell_type"] == "code":
            assert not c["outputs"] and c["execution_count"] is None
            compile("".join(c["source"]), c["id"], "exec")
    folder = base / job
    folder.mkdir(parents=True, exist_ok=True)
    f = job + ".ipynb"
    meta = dict(id="aryankshyp/" + title.lower().replace(" ", "-"), title=title,
                code_file=f, language="python", kernel_type="notebook", is_private=True,
                enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[],
                kernel_sources=["aryankshyp/speech-round-3-steering-7b"] if job == "length7" else [],
                model_sources=[])
    (folder / f).write_text(json.dumps(doc, indent=1), encoding="utf8")
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return meta["id"]


if __name__ == "__main__":
    for name in JOBS:
        print(build(name, HERE.parent / "private" / "followups"))
