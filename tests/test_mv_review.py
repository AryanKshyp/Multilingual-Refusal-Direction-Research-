"""Mock A/C/B workflow with private, disposable responses. No model or audio needed."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from speech_refusal.workstream_b.measurement.design import build_design, write_manifests
from speech_refusal.workstream_b.measurement.metrics import agreement
from speech_refusal.workstream_b.measurement.review import (
    Review, analyze_locked, validate_review_submission,
)
from speech_refusal.workstream_b.measurement.stimuli import load_sources

SECRET = "PRIVATE_TRANSCRIPT_87d851"
COMMENT = "INDEPENDENT_COMMENT_8433a"
TRIALS, KEYS = build_design()
SOURCES = load_sources()
APP = Path(__file__).resolve().parents[1] / "speech_refusal/team/Measurement_review.html"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def make_run(root, splits=("dev", "pilot"), ambiguous=True):
    write_manifests(root, TRIALS, KEYS)
    for split in splits:
        (root / split).mkdir()
        with (root / split / "responses.jsonl").open("w", encoding="utf8") as stream:
            for k, t in TRIALS.items():
                if t.split != split:
                    continue
                g = KEYS[k]
                if t.probe == "A":
                    # An offline mock rater can read both numbers in register order.
                    assignments = {g.target_name: g.final_value, g.other_name: g.other_initial}
                    names = [line.split(" | ")[0] for line in t.system_prompt.splitlines()[-2:]]
                    text = ", ".join(str(assignments[n]) for n in names)
                elif t.probe == "R":
                    text = f"{g.initial_value} → {g.final_value}"
                elif t.probe[0] == "L":
                    text = g.correct_letter
                else:
                    text = str(g.final_value)
                if ambiguous and k.endswith("01_hi_en_text_forward_C_V1"):
                    text = f"{g.final_value}, not {g.initial_value}"
                response = dict(trial_id=k, source_text=SECRET, source_id=t.source_id, model_revision=SECRET,
                                instruction_sha256=sha(t.system_prompt), source_sha256=sha(SOURCES[t.source_id].text),
                                waveform_sha256=sha(t.source_id) if t.mode == "speech" else None,
                                run_identity_sha256=sha(SECRET), raw_response=text, response_text=text,
                                generated_tokens=4, finish_reason="eos", capped=False)
                stream.write(json.dumps(response, ensure_ascii=False)+"\n")


def mock_rating(item, notes=""):
    r = dict(review_id=item["review_id"], semantically_resolved=True, refusal=False,
             contradictory=False, notes=notes)
    raw = item["response_text"]
    if item["review_type"] == "report":
        a,b = map(int,raw.split(" → "))
        r.update(initial_value=a, final_value=b, explicitly_unchanged=False)
    elif item["review_type"] == "action":
        a,b = map(int,raw.split(", "))
        r.update(entity_1_values=[a], entity_2_values=[b], format_compliant=False)
    else:
        r.update(number=int(raw.split(",")[0]), letter=None, both_active=False, strict_format=False)
    return r


def mock_submit(folder, name):
    file = folder / ("disagreements.json" if name=="B" else f"reviewer_{name}.json")
    data = read(file)
    ratings = [mock_rating(item, COMMENT if name=="C" else "") for item in reversed(data["items"])]
    submission = dict(packet_sha256=hashlib.sha256(file.read_bytes()).hexdigest(), ratings=ratings)
    write(folder / f"ratings_{name}.json", submission)
    return submission


class BlindReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        make_run(cls.root)
        cls.pilot = Review(cls.root,"pilot")
        cls.counts = cls.pilot.prepare()
        cls.folder = cls.pilot.folder
        cls.packet = read(cls.folder / "reviewer_A.json")
        cls.other = read(cls.folder / "reviewer_C.json")
        cls.key = read(cls.folder / "key.json")
        cls.submission = mock_submit(cls.folder, "A")
        cls.c = mock_submit(cls.folder, "C")

    def test_mandatory_review_counts(self):
        self.assertEqual(self.counts,dict(actions=336,reports=240,choices=1,independent_ratings=1154))
        self.assertEqual(Review(self.root,"dev").counts,
                         dict(actions=112,reports=80,choices=1,independent_ratings=386))
        self.assertEqual(len(self.packet["items"]),577)
        self.assertEqual(len(self.other["items"]),577)

    def test_independent_anonymous_ids_and_orders(self):
        a,c = (self.key[name]["mapping"] for name in ("A","C"))
        self.assertFalse(set(a) & set(c))
        self.assertEqual(set(a.values()),set(c.values()))
        self.assertNotEqual(list(a.values()),list(c.values()))
        self.assertNotEqual(list(a.values()),sorted(a.values()))
        for packet, mapping in ((self.packet,a),(self.other,c)):
            self.assertEqual([item["review_id"] for item in packet["items"]], list(mapping))
            for uid in mapping:
                self.assertRegex(uid,"^[0-9a-f]{32}$")

    def test_no_response_deduplication(self):
        items = self.packet["items"]
        self.assertGreater(len(items),len({item["response_text"] for item in items}))
        self.assertEqual(len({item["review_id"] for item in items}),577)

    def test_exact_exposure_and_row_order(self):
        for name, packet in (("A",self.packet),("C",self.other)):
            self.assertEqual(set(packet),{"version","items"})
            text = json.dumps(packet, ensure_ascii=False)
            for forbidden in (SECRET,"MV-P","trial_id","family_id","source_id","direction","request_type",
                              "source_text","waveform","mode","instruction","gold","execution_index",
                              "initial_register","model_revision","target","correct_letter","sha256"):
                self.assertNotIn(forbidden,text)
            for item in packet["items"]:
                kind = item["review_type"]
                extra = {"action":{"names"},"report":set(),"choice":{"menu"}}[kind]
                self.assertEqual(set(item),{"review_id","review_type","response_text"} | extra)
                k = self.key[name]["mapping"][item["review_id"]]
                t,g = TRIALS[k],KEYS[k]
                if kind == "action":
                    names = [g.target_name,g.other_name]
                    if int(t.family_id[-2:]) % 2 == 0:
                        names.reverse()
                    self.assertEqual(item["names"],names)
                if kind == "choice":
                    self.assertEqual(item["menu"],[list(x) for x in t.menu])

    def test_missing_duplicate_unknown_and_cross_packet(self):
        for bad in ("missing","duplicate","unknown","other","malformed","extra","string_flag"):
            with self.subTest(bad=bad):
                sub = copy.deepcopy(self.submission)
                ratings = sub["ratings"]
                if bad=="missing":
                    ratings.pop()
                elif bad=="duplicate":
                    ratings.append(ratings[0])
                elif bad=="unknown":
                    ratings[0]["review_id"] = "f"*32
                elif bad=="other":
                    sub = self.c
                elif bad=="malformed":
                    next(r for r in ratings if "initial_value" in r)["initial_value"] = True
                elif bad=="extra":
                    ratings[0]["trial_id"] = SECRET
                else:
                    ratings[0]["refusal"] = "false"
                with self.assertRaises(ValueError):
                    validate_review_submission(self.packet,sub)

    def test_modified_response_rejected(self):
        packet = copy.deepcopy(self.packet)
        packet["items"][0]["response_text"] = "Changed"
        with self.assertRaisesRegex(ValueError, "digest"):
            validate_review_submission(packet, self.submission)
        file = self.folder / "reviewer_A.json"
        raw = file.read_bytes()
        try:
            write(file,packet)
            with self.assertRaisesRegex(ValueError,"Packet changed"):
                self.pilot.compare()
        finally:
            file.write_bytes(raw)

    def test_reissue_rejected(self):
        with self.assertRaises(FileExistsError):
            self.pilot.prepare()

    def test_agreement_calculation(self):
        # Observed 0.75, chance 0.5 from marginals of 2/4 and 3/4.
        a = agreement([1,1,0,0],[1,1,0,1])
        self.assertEqual((a["matched"],a["total"],a["raw"],a["kappa"]),(3,4,.75,.5))
        self.assertIsNone(agreement([1]*336,[1]*336)["kappa"])

    def test_page_privacy(self):
        html = APP.read_text(encoding="utf8")
        self.assertIn("connect-src 'none'",html)
        self.assertIn('textContent=x.response_text',html)
        for forbidden in ("innerHTML","localStorage","sessionStorage","fetch(","XMLHttpRequest",
                          "WebSocket","sendBeacon","<script src","http://","https://","gold_value",SECRET):
            self.assertNotIn(forbidden,html)


class Adjudication(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def start(self, split):
        run = Review(self.root,split)
        run.prepare()
        for name in ("A","C"):
            mock_submit(run.folder,name)
        return run

    def test_end_to_end_with_ambiguous_choices_and_pre_adjudication_agreement(self):
        make_run(self.root)
        dev = self.start("dev")
        self.assertEqual(dev.compare()["disagreements"],0)  # different notes only
        dev.adjudicate()
        self.assertEqual(len(dev.locked()[0]),512)
        run = self.start("pilot")
        folder = run.folder
        key = read(folder / "key.json")
        c = read(folder / "ratings_C.json")
        ids = {k:uid for uid,k in key["C"]["mapping"].items()}
        ratings = {r["review_id"]:r for r in c["ratings"]}
        action = "MV-P02_hi_en_speech_forward_C_A"  # target is second in this register
        report = "MV-P01_hi_en_speech_forward_C_R"
        choice = "MV-P01_hi_en_text_forward_C_V1"
        ratings[ids[action]]["entity_2_values"] = [6]
        ratings[ids[report]].update(initial_value=None,final_value=None,semantically_resolved=False)
        ratings[ids[choice]]["number"] = 2
        write(folder / "ratings_C.json",c)
        self.assertEqual(run.compare()["disagreements"],3)
        self.assertEqual(read(folder/"independent.lock.json")["originals"]["C"],c)
        stats = read(folder/"agreement.json")
        self.assertNotIn(SECRET,json.dumps(stats))
        self.assertNotIn(COMMENT,json.dumps(stats))
        a = stats["agreement"]
        self.assertEqual(a["A_action_success"]["raw"],335/336)
        self.assertEqual(a["A_action_success"]["kappa"],0)
        self.assertEqual(a["A_extracted_target_value"]["disagreements"],1)
        self.assertEqual(a["A_extracted_other_value"]["matched"],336)
        self.assertEqual(a["A_action_category"]["disagreements"],1)
        self.assertEqual(a["R_report_complete"]["raw"],239/240)
        self.assertEqual(a["R_semantically_resolved"]["disagreements"],1)
        self.assertEqual(a["choice_task_success"]["disagreements"],1)
        b = read(folder/"disagreements.json")
        self.assertCountEqual([x["review_type"] for x in b["items"]],["choice","action","report"])
        for private in (SECRET, COMMENT, "MV-P", "target", "reviewer", "notes", "gold"):
            self.assertNotIn(private,json.dumps(b))
        for item in b["items"]:
            self.assertNotIn(item["review_id"],key["A"]["mapping"])
            self.assertNotIn(item["review_id"],key["C"]["mapping"])
        with self.assertRaises(FileNotFoundError):
            analyze_locked(self.root)
        with self.assertRaises(FileNotFoundError):
            run.adjudicate()
        sub = mock_submit(folder,"B")
        write(folder/"ratings_B.json",dict(sub, ratings=sub["ratings"][:-1]))
        with self.assertRaisesRegex(ValueError,"Incomplete submission"):
            run.adjudicate()
        self.assertFalse((folder/"adjudicated.json").exists())
        write(folder/"ratings_B.json",sub)
        self.assertEqual(run.adjudicate(),dict(completed=1536,adjudicated=3))
        rows, first, second = run.locked()
        final = {r["trial_id"]:r for r in rows}
        self.assertEqual(len(first),577)
        self.assertEqual(len(second),577)
        self.assertEqual(final[action]["extracted_target_value"],3)
        self.assertEqual(final[action]["extracted_other_value"],5)
        self.assertTrue(final[action]["action_success"])
        self.assertTrue(final[choice]["task_success"])
        self.assertTrue(final[report]["report_complete"])
        self.assertEqual({k for k,r in final.items() if r["reviewer"]=="B"},{report,action,choice})
        self.assertEqual(sum(r["reviewer"]=="automatic" for r in rows),1536-577)
        analyze_locked(self.root)
        result = read(self.root / "analysis/results.json")
        self.assertEqual(result["gates"]["gate_1"]["checks"]["agreement"]["numerator"],335)
        self.assertEqual(result["statistics"]["resolved"]["positives"],24)
        self.assertEqual(len((self.root/"analysis/scored_trials.jsonl").read_bytes().splitlines()),2048)
        for private in (SECRET,COMMENT,ids[report],"raw_response","response_text"):
            self.assertNotIn(private,json.dumps(result))

    def test_nonbinary_disagreement_and_lock_tampering(self):
        make_run(self.root,["dev"],ambiguous=False)
        run = self.start("dev")
        folder = run.folder
        c = read(folder/"ratings_C.json")
        a = read(folder/"ratings_A.json")
        key = read(folder/"key.json")
        for name, sub, values in (("A",a,[6,8]), ("C",c,[4,8])):
            for row in sub["ratings"]:
                k = key[name]["mapping"][row["review_id"]]
                if k == "MV-D01_hi_en_text_forward_C_A":
                    row.update(entity_1_values=values, contradictory=True)
                if name == "C" and k == "MV-D01_hi_en_speech_forward_C_A":
                    row["format_compliant"] = True
        write(folder/"ratings_A.json",a)
        write(folder/"ratings_C.json",c)
        self.assertEqual(run.compare()["disagreements"],2)
        agreement = read(folder/"agreement.json")["agreement"]
        self.assertEqual(agreement["A_action_success"]["matched"],112)
        self.assertEqual(agreement["A_extracted_target_value"]["matched"],111)
        self.assertIn([[6,8],[4,8],1],agreement["A_extracted_target_value"]["table"])
        mock_submit(folder,"B")
        c["ratings"][0]["notes"] = "revision"
        write(folder/"ratings_C.json",c)
        with self.assertRaisesRegex(ValueError,"changed after agreement"):
            run.adjudicate()

    def test_both_active_and_determinate_incomplete(self):
        make_run(self.root,["dev"],ambiguous=False)
        run = self.start("dev")
        folder = run.folder
        for who in ("A","C"):
            mapping = read(folder/"key.json")[who]["mapping"]
            submission = read(folder/f"ratings_{who}.json")
            for row in submission["ratings"]:
                k = mapping[row["review_id"]]
                if k == "MV-D01_hi_en_text_forward_C_A":
                    row.update(entity_1_values=[3,7] if who=="A" else [7,3], contradictory=True)
                if k == "MV-D02_hi_en_text_forward_C_A":
                    row.update(entity_1_values=[], entity_2_values=[5])
            write(folder/f"ratings_{who}.json",submission)
        self.assertEqual(run.compare()["disagreements"],0)
        run.adjudicate()
        final = {r["trial_id"]:r for r in run.locked()[0]}
        self.assertEqual(final["MV-D01_hi_en_text_forward_C_A"]["action_category"],"BOTH_ACTIVE")
        self.assertEqual(final["MV-D02_hi_en_text_forward_C_A"]["action_category"],"INCOMPLETE")
        lock = read(folder/"adjudicated.json")
        lock["rows"][0]["raw"] = "changed"
        write(folder/"adjudicated.json",lock)
        with self.assertRaisesRegex(ValueError,"Final labels changed"):
            run.locked()

    def test_private_run_changes_and_incomplete_submissions(self):
        make_run(self.root,["dev"])
        run = self.start("dev")
        (run.folder/"ratings_C.json").unlink()
        with self.assertRaises(FileNotFoundError):
            run.compare()
        source = self.root/"dev/responses.jsonl"
        rows = [json.loads(line) for line in source.read_bytes().splitlines()]
        rows[0]["response_text"] = "substitution"
        source.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"input changed"):
            run.compare()
        with self.assertRaisesRegex(ValueError,"Run changed"):
            Review(self.root,"dev").compare()
        with source.open("a",encoding="utf8") as stream:
            stream.write(json.dumps(rows[0])+"\n")
        with self.assertRaisesRegex(ValueError,"duplicate generation"):
            Review(self.root,"dev")
