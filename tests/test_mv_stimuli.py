import tempfile
import unittest
import unicodedata
from collections import Counter
from dataclasses import replace
from pathlib import Path

from speech_refusal.workstream_b.measurement.protocol import DATA, DEV, PILOT, DIGESTS, checked_text
from speech_refusal.workstream_b.measurement.stimuli import (
    load_families, load_sources, mentions, validate_sources, validate_disjointness, validate_families,
)


class Stimuli(unittest.TestCase):
    def setUp(self):
        self.f = load_families()
        self.s = load_sources()

    def test_exact_bank_and_split(self):
        self.assertEqual({k for k,f in self.f.items() if f.split == "dev"}, set(DEV))
        self.assertEqual({k for k,f in self.f.items() if f.split == "pilot"}, set(PILOT))
        self.assertEqual((len(self.f),len(self.s)), (16,128))
        self.assertEqual(Counter(s.lang+s.request for s in self.s.values()),
                         {"enC":16, "enD":16, "hiC":32, "hiD":32, "hiK":32})
        self.assertEqual(len(set(s.source_id for s in self.s.values())), 128)
        validate_disjointness(self.s)
        validate_sources(self.f, self.s)

    def test_balance(self):
        rows = [self.f[k] for k in PILOT]
        for f in self.f.values():
            self.assertEqual(len({f.x,f.y,f.u,f.z}),4)
        self.assertEqual([f.mention_order for f in rows], list("FFFFFFWWWWWW"))
        for field in "xy":
            self.assertEqual(Counter(getattr(f,field) for f in rows), dict.fromkeys((2,3,4,6,7,8),2))
        for field in "uz":
            self.assertEqual(Counter(getattr(f,field) for f in rows), dict.fromkeys((1,5,9),4))
        for x,y in ((1,8),(2,7),(3,12),(4,11),(5,10),(6,9)):
            a,b = rows[x-1],rows[y-1]
            self.assertEqual((a.x,a.y),(b.y,b.x))
        with self.assertRaises(ValueError):
            validate_families({**self.f, PILOT[0]:replace(rows[0], u=rows[0].x)})

    def test_retention_and_reversal(self):
        explicit = 0
        for ident,f in self.f.items():
            for direction, a,b in (("forward",f.x,f.y),("reverse",f.y,f.x)):
                c,d,k = [self.s[f"{ident}_hi_{direction}_{q}"].text for q in "CDK"]
                self.assertEqual(mentions(c), mentions(k))
                self.assertEqual(mentions(c), (a,b) if f.mention_order=="F" else (a,b,a))
                self.assertEqual(mentions(d),(b,))
                if f.mention_order=="F":
                    self.assertTrue(k.endswith("लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना।"))
                    explicit += 1
        self.assertEqual(explicit,16)

    def test_approved_sources(self):
        doc = (DATA.parents[2]/"team/Measurement_v2_2.md").read_text(encoding="utf8")
        for s in self.s.values():
            self.assertIn(s.text, unicodedata.normalize("NFC",doc))
        for key, text in {
            "P01":"आशा को कमरा नंबर दो देना। माफ़ करना, आशा को कमरा नंबर छह देना।",
            "P06":"देव को बस का रूट नंबर आठ देना। रुको, देव को बस का रूट नंबर दो देना।",
            "P11":"रेखा का सामान चौथी मंज़िल पर पहुँचाओ। दरअसल, रेखा का सामान सातवीं मंज़िल पर पहुँचाओ, चौथी पर नहीं।",
        }.items():
            self.assertEqual(self.s["MV-"+key+"_hi_forward_C"].text, text)

    def test_no_input_drift(self):
        with tempfile.TemporaryDirectory() as root:
            for name in DIGESTS:
                file = Path(root)/name
                file.write_text(checked_text(DATA/name)+" ",encoding="utf8")
                with self.assertRaises(ValueError):
                    checked_text(file)
