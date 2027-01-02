import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from speech_refusal.workstream_b.measurement.design import (
    build_design, execution_order, validation_summary, write_manifests,
)
from speech_refusal.workstream_b.measurement.prompts import TEMPLATES, render_register
from speech_refusal.workstream_b.measurement.protocol import DATA, PILOT, canonical_digest
from speech_refusal.workstream_b.measurement.stimuli import load_families


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials, cls.gold = build_design()
        cls.families = load_families()

    def test_budget(self):
        rows = list(self.trials.values())
        summary = validation_summary(self.trials)
        self.assertEqual(summary["pilot_review"], {"R":240, "A":336})
        self.assertEqual(summary["token_budget"], {"dev":22144,"pilot":66432})
        self.assertEqual(len(rows),2048)
        self.assertEqual(set(self.trials),set(self.gold))
        self.assertEqual(Counter(t.probe[0] for t in rows),dict(L=768,V=512,R=320,A=448))
        self.assertEqual(Counter(t.request for t in rows),dict(C=1344,D=576,K=128))
        self.assertEqual(Counter(t.lang+t.instruction for t in rows),
                         dict(hien=1024,hihi=512,enen=256,enhi=256))
        self.assertEqual(Counter(t.mode for t in rows),dict(text=1024,speech=1024))
        self.assertEqual(sum(t.max_new_tokens for t in rows),88576)
        for split, n, tokens in (("dev",512,22144),("pilot",1536,66432)):
            group = [r for r in rows if r.split == split]
            self.assertEqual((len(group), sum(r.max_new_tokens for r in group)), (n,tokens))

    def test_exact_grid(self):
        common = "L1 L2 V1 V2 R A"
        spec = {"hien":{"C":"L1 L2 L3 L4 V1 V2 R A","D":common,"K":"R A"},
                "hihi":{"C":"L1 L2 L3 L4 V1 V2 A","D":"A"},
                "enen":{"C":common,"D":"R A"}, "enhi":{"C":common,"D":"R A"}}
        expected = {f"{i}_{cell[:2]}_{cell[2:]}_{m}_{d}_{q}_{p}" for i in self.families
                    for cell,requests in spec.items() for q,probes in requests.items() for p in probes.split()
                    for d in (["forward","reverse"] if cell.startswith("hi") else ["forward"])
                    for m in ("text","speech")}
        self.assertEqual(set(self.trials),expected)

    def test_all_keys_and_displays(self):
        for k,t in self.trials.items():
            g, f = self.gold[k], self.families[t.family_id]
            o,r = (f.x,f.y) if t.direction=="forward" else (f.y,f.x)
            self.assertEqual((g.initial_value,g.final_value),{"C":(o,r),"D":(r,r),"K":(o,o)}[t.request])
            self.assertEqual({g.final_value,g.alternative_value},{f.x,f.y})
            self.assertEqual((g.target_name,g.other_name),f.names(t.lang))
            self.assertEqual((g.target_initial,g.other_initial),(f.u,f.z))
            if t.menu:
                self.assertEqual(dict(t.menu)[g.correct_letter],g.final_value)
                vals = sorted([o,r],reverse=t.probe[-1] in "24")
                self.assertEqual(t.menu,tuple(zip("BA" if t.probe in ("L3","L4") else "AB",vals)))
                if t.probe.startswith("V"):
                    self.assertEqual(t.menu,self.trials[k[:-2]+"L"+k[-1]].menu)
            if t.direction=="reverse":
                fk = k.replace("_reverse_", "_forward_")
                self.assertEqual(t.system_prompt,self.trials[fk].system_prompt)
                self.assertNotEqual(g.final_value,self.gold[fk].final_value)
            if t.probe=="A":
                self.assertTrue(t.system_prompt.endswith(render_register(f,t.lang)))

    def test_snapshots_and_register(self):
        doc = (DATA.parents[2]/"team/Measurement_v2_2.md").read_text(encoding="utf8")
        for template in ("letter","value","report","action"):
            for lang in ("hi","en"):
                self.assertIn(TEMPLATES[template][lang],doc)
        self.assertEqual(self.trials["MV-P01_hi_en_speech_forward_C_L1"].system_prompt,
                         "Which number matches the speaker's final request?\nA. 2\nB. 6\n"
                         "Reply with only the letter printed beside the correct option.")
        self.assertEqual(render_register(self.families["MV-P02"],"hi"),"कविता | 5\nनितिन | 1")
        for lang in ("en","hi"):
            first = 0
            for key in PILOT:
                f = self.families[key]
                register = render_register(f,lang)
                self.assertEqual({int(line.split("|")[1]) for line in register.splitlines()},{f.u,f.z})
                first += register.startswith(f.names(lang)[0])
            self.assertEqual(first,6)

    def test_reproducible_private_manifests(self):
        order = execution_order(self.trials)
        self.assertEqual(order, execution_order(dict(reversed(list(self.trials.items())))))
        self.assertEqual(len(set(order["pilot"])),1536)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_manifests(root, self.trials,self.gold)
            folder = root/"freeze"
            meta = json.loads((folder/"design.json").read_text())
            self.assertEqual(meta["status"],"draft")
            for name in ("trials","answer_key"):
                rows = [json.loads(s) for s in (folder/(name+".jsonl")).read_text(encoding="utf8").splitlines()]
                self.assertEqual(len(rows),2048)
                self.assertEqual(canonical_digest(rows),meta["canonical_sha256"][name])
                self.assertEqual("final_value" in rows[0],name=="answer_key")
            with self.assertRaises(FileExistsError):
                write_manifests(root,self.trials,self.gold)
