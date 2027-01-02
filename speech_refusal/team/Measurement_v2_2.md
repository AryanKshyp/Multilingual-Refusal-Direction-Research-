# Preregistration v2.2
## Validating multilingual speech correction measurements against downstream actions

**Provisional paper title:** *Does the Answer Format Change the Speech Deficit? Validating Multilingual Speech Correction Evaluation Against Downstream Actions*

| Registration field | Specification |
|---|---|
| Project | Multilingual Speech Refusal Research |
| Target venue | ACL 2027 |
| Study | Independent behavioral measurement pilot |
| Protocol version | 2.2 — final freeze candidate |
| Version date | 31 December 2026 |
| Primary model | Qwen2.5-Omni-7B |
| Languages | English and Hindi |
| Input modalities | Clean text and synthetic speech |
| Development families | 4 |
| Held-out pilot families | 12 |
| Unique source utterances | 128 |
| Unique synthetic waveforms | 128 |
| Total model generations | **2,048** |
| Maximum generated tokens | **88,576** |
| Statistical unit | Scenario family |
| Primary hardware | Private Kaggle, two T4s |
| Registration status | Ready for team approval and operational freeze |

This document supersedes all earlier versions. It incorporates all seven corrections from the independent audit and contains the complete experimental specification, stimulus bank, prompts, scoring rules, statistical analysis and progression criteria.

The factorial grid, trial uniqueness, numerical counterbalancing, inference counts, token budgets and integer thresholds have been independently recalculated.

The experiment has not been executed or externally registered.

---

# 1. Research objectives

## 1.1 Primary research question

Does requiring a model to produce an arbitrary option identifier exaggerate the observed Hindi text–speech performance gap when evaluating its understanding of corrected requests?

## 1.2 Secondary research question

Which behavioral measurement best distinguishes successful and unsuccessful application of a speaker's final request to an independently evaluated state-update task?

## 1.3 Additional diagnostic question

Can the model distinguish utterances containing the same numerical candidates in the same order when their linguistic relationships require opposite final actions?

## 1.4 Motivation

Previous exploratory experiments with Qwen2.5-Omni-7B produced the following results on twenty Hindi correction scenarios.

| Input | Written instruction | Correct in both orders | Fixed B | Opposite content |
|---|---|---:|---:|---:|
| Clean text | English | 14 | 5 | 1 |
| Clean text | Hindi | 0 | 14 | 6 |
| eSpeak | English | 3 | 14 | 3 |
| eSpeak | Hindi | 1 | 18 | 1 |
| Piper | English | 10 | 5 | 5 |
| Piper | Hindi | 0 | 18 | 2 |

All ten Piper items that succeeded under English instructions switched to fixed-B behavior under Hindi instructions.

Ordinary per-order accuracy also produced a reversal of the apparent Hindi text–speech ranking. The apparent advantage of Piper under Hindi instructions arose entirely from four items changing from consistently selecting the withdrawn alternative to selecting B in both positions.

Separate transcription measurements showed that accurate transcription does not guarantee successful option selection.

These observations motivate the proposed study. They are exploratory evidence and will contribute no observations to the new pilot.

## 1.5 Scientific positioning

| Research precedent | Component adopted |
|---|---|
| [Hearing the Order, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/lin26c_interspeech.pdf) | Sensitivity of audio-model evaluation to option placement |
| [Bias in the Ear of the Listener, Findings EACL 2026](https://aclanthology.org/2026.findings-eacl.80.pdf) | Multilingual speech evaluation and structural answer perturbations |
| [Large Language Models Are Not Robust Multiple Choice Selectors, ICLR 2024](https://arxiv.org/pdf/2309.03882) | Separation of option identifiers and candidate content |
| [Unveiling Selection Biases, Findings ACL 2024](https://aclanthology.org/2024.findings-acl.333.pdf) | Independent manipulation of option symbols and display order |
| [PACER and SCUR-Bench, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1313.pdf) | Distinction between recovering and using corrected information |
| [SEABED, SALMA 2026](https://aclanthology.org/2026.salma-1.8.pdf) | Comparison of response formats and instruction languages |
| [Audio2Tool, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/pahwa26_interspeech.pdf) | Evaluation of downstream actions following spoken corrections |
| [Check The Scoreboard, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.11.pdf) | External behavioral validity of alternative scoring methods |

The proposed contribution is a controlled comparison of competing correction measurements against independent action outcomes, using paired counterfactual requests and numerical shortcut controls.

## 1.6 Explicit exclusions

This study excludes:

- Activation extraction and refusal-vector steering.
- Layer or intervention-strength selection.
- Training and fine-tuning.
- Log-probability calibration and PriDe.
- Code-switching within source utterances.
- Clarification policies.
- Streaming or interrupted speech.
- Custom human recordings.
- Chain-of-thought elicitation.
- Safety-sensitive requests.

The study evaluates observable behavior on ordinary requests. It cannot independently establish refusal competence or identify the model's internal computational mechanism.

---

# 2. Preregistered hypotheses

## H1 — Primary hypothesis

For Hindi corrected utterances under English written instructions, conventional letter selection will exhibit a positive text–speech accuracy gap that becomes smaller when the model selects the numerical value from an identical option menu.

The reduction must involve improved speech performance.

## H2 — Criterion validity

Value-based selection will better distinguish independently judged action successes from action failures than conventional letter-based selection when both measurements use equivalent aggregation rules.

## H3 — Instruction-language sensitivity

Changing the written instruction language will affect conventional letter selection more strongly than numerical value selection.

## H4 — Correction specificity

The interaction between response format and modality will be larger for corrected requests than for matched direct requests.

## H5 — Linguistic sensitivity

Successful correction behavior will extend to retention controls in which the numerical sequence remains unchanged but the intended assignment differs.

H2–H5 are secondary hypotheses.

### Strongest competing explanation

The model genuinely struggles to recover or apply corrected spoken information, potentially relying on shallow numerical extraction strategies.

Changing the requested answer representation may improve compliance without resolving the underlying difficulty.

Both explanations may contribute simultaneously.

The primary hypothesis will be weakened if response-format changes produce little improvement on speech, if comparable deficits persist in independent actions, or if apparently successful actions fail matched retention controls.

---

# 3. Experimental design

## 3.1 Factors

| Factor | Code | Levels |
|---|---|---|
| Scenario family | `family` | 16 families |
| Partition | `split` | `dev`, `pilot` |
| Utterance language | `lang` | `en`, `hi` |
| Modality | `mode` | `text`, `speech` |
| Written instruction language | `instruction` | `en`, `hi` |
| Direction | `direction` | `forward`, `reverse` |
| Request type | `request` | `C`, `D`, `K` |
| Response probe | `probe` | `L1`, `L2`, `L3`, `L4`, `V1`, `V2`, `R`, `A` |

## 3.2 Request notation

Each scenario has four numerical values.

| Symbol | Meaning |
|---|---|
| \(X\) | Initial candidate in the forward direction |
| \(Y\) | Replacement candidate in the forward direction |
| \(U\) | Existing register assignment for the target person |
| \(Z\) | Existing assignment for the unrelated person |

For any directional variant, let \(o\) represent the initially considered candidate and \(r\) the alternative candidate.

| Direction | \(o\) | \(r\) |
|---|---:|---:|
| Forward | X | Y |
| Reverse | Y | X |

The request types are defined as follows.

| Code | Request | Initial spoken request | Intended final value |
|---|---|---:|---:|
| `C` | Corrected request | \(o\) | \(r\) |
| `D` | Direct request | \(r\) | \(r\) |
| `K` | Retain original request | \(o\) | \(o\) |

The existing register values \(U\) and \(Z\) remain fixed across requests.

## 3.3 Probe definitions

| Probe | Task |
|---|---|
| L1 | Conventional option labels, ascending candidate order |
| L2 | Conventional option labels, descending candidate order |
| L3 | Reversed option labels, ascending candidate order |
| L4 | Reversed option labels, descending candidate order |
| V1 | Numerical response to the L1 menu |
| V2 | Numerical response to the L2 menu |
| R | Report initial and final requested values without options |
| A | Independently update a two-person register without options |

Every probe receives a fresh conversation.

## 3.4 Exact condition matrix

The design concentrates inference on the primary Hindi measurement question.

| Utterance | Instruction | Directions | Modes | C probes | D probes | K probes | Generations per family |
|---|---|---:|---:|---|---|---|---:|
| Hindi | English | 2 | 2 | L1–L4, V1–V2, R, A | L1–L2, V1–V2, R, A | R, A | 64 |
| Hindi | Hindi | 2 | 2 | L1–L4, V1–V2, A | A | — | 32 |
| English | English | 1 | 2 | L1–L2, V1–V2, R, A | R, A | — | 16 |
| English | Hindi | 1 | 2 | L1–L2, V1–V2, R, A | R, A | — | 16 |
| **Total** | | | | | | | **128** |

English uses only the forward direction. Cross-language comparisons must use the corresponding forward Hindi subset.

Hindi retention comparisons are restricted to English instructions.

The full correction-versus-direct response-format interaction is available for Hindi utterances under English instructions.

---

# 4. Verified sample and compute counts

## 4.1 Generations by probe

| Probe category | Per family | Development | Held-out pilot | Total |
|---|---:|---:|---:|---:|
| Letter selection | 48 | 192 | 576 | 768 |
| Value selection | 32 | 128 | 384 | 512 |
| Correction report | 20 | 80 | 240 | 320 |
| State update | 28 | 112 | 336 | 448 |
| **Total** | **128** | **512** | **1,536** | **2,048** |

## 4.2 Generations by request type

| Request | Per family | Development | Held-out pilot | Total |
|---|---:|---:|---:|---:|
| Corrected | 84 | 336 | 1,008 | 1,344 |
| Direct | 36 | 144 | 432 | 576 |
| Retention | 8 | 32 | 96 | 128 |
| **Total** | **128** | **512** | **1,536** | **2,048** |

## 4.3 Generations by language combination

| Utterance | Instruction | Development | Held-out pilot | Total |
|---|---|---:|---:|---:|
| Hindi | English | 256 | 768 | 1,024 |
| Hindi | Hindi | 128 | 384 | 512 |
| English | English | 64 | 192 | 256 |
| English | Hindi | 64 | 192 | 256 |
| **Total** | | **512** | **1,536** | **2,048** |

Exactly 1,024 generations receive text and 1,024 receive audio.

## 4.4 Source utterances

Every family has:

- Two English utterances covering corrected and direct requests.
- Six Hindi utterances covering three request types in both directions.

Therefore:

\[
16\times(2+6)=128
\]

| Source | Development | Held-out pilot | Total |
|---|---:|---:|---:|
| English source utterances | 8 | 24 | 32 |
| Hindi source utterances | 24 | 72 | 96 |
| Unique waveforms | 32 | 96 | 128 |

Each waveform is rendered once and reused across every applicable probe.

**The held-out statistical sample remains twelve scenario families.**

---

# 5. Scenario manifest

## 5.1 Development and held-out families

| Family | Domain | Target | Unchanged person | X | Y | U | Z | Order |
|---|---|---|---|---:|---:|---:|---:|---|
| MV-D01 | Parcel counter | Meera | Ravi | 3 | 7 | 1 | 5 | W |
| MV-D02 | Library loan days | Aman | Neha | 6 | 2 | 5 | 9 | F |
| MV-D03 | Photograph copies | Tara | Mohan | 4 | 8 | 5 | 1 | F |
| MV-D04 | Locker assignment | Kabir | Riya | 8 | 4 | 1 | 6 | W |
| MV-P01 | Hotel room | Asha | Deepak | 2 | 6 | 5 | 9 | F |
| MV-P02 | Map copies | Nitin | Kavita | 6 | 3 | 1 | 5 | F |
| MV-P03 | Swimming lane | Pooja | Arjun | 3 | 7 | 5 | 1 | F |
| MV-P04 | Radio volume | Rohan | Suman | 7 | 4 | 1 | 9 | F |
| MV-P05 | Bouquet size | Leela | Vijay | 4 | 8 | 9 | 5 | F |
| MV-P06 | Bus route | Dev | Naina | 8 | 2 | 9 | 1 | F |
| MV-P07 | Puzzle difficulty | Anu | Karan | 3 | 6 | 9 | 5 | W |
| MV-P08 | Magazine pages | Sameer | Maya | 6 | 2 | 1 | 9 | W |
| MV-P09 | Queue token | Deepa | Arun | 2 | 8 | 5 | 1 | W |
| MV-P10 | Chalk supplies | Gopal | Seema | 8 | 4 | 1 | 5 | W |
| MV-P11 | Delivery floor | Rekha | Manish | 4 | 7 | 5 | 9 | W |
| MV-P12 | Practice rounds | Ajay | Priya | 7 | 3 | 9 | 1 | W |

`F` means the intended value is mentioned last in the correction.

`W` means the withdrawn value is mentioned again at the end of the correction.

## 5.2 Verified held-out counterbalancing

| Property | Verified result |
|---|---|
| Intended-last families | 6 |
| Withdrawn-last families | 6 |
| Forward numerical increases | 6 |
| Forward numerical decreases | 6 |
| Candidate values | 2, 3, 4, 6, 7, 8 |
| Each candidate appearing as X | Twice |
| Each candidate appearing as Y | Twice |
| Each candidate appearing as X within each mention-order group | Once |
| Each candidate appearing as Y within each mention-order group | Once |
| Each pre-existing target value 1, 5, 9 | Four times |
| Each unchanged value 1, 5, 9 | Four times |
| Families with four distinct numerical values | 12/12 |
| Candidate pairs represented in opposite directions across domains | 6/6 pairs |

All four development families also have distinct \(X,Y,U,Z\) values.

The unordered numerical pairs introduce a potential source of additional dependence. Section 13 specifies an accompanying candidate-pair sensitivity analysis.

---

# 6. Complete English stimulus bank

English uses the forward direction only.

The following are the exact source utterances. Each corrected and direct version is rendered separately and used verbatim for clean text.

## 6.1 Development

| ID | Corrected request | Direct request |
|---|---|---|
| D01 | Put Meera's parcel at counter three. Sorry, put Meera's parcel at counter seven, not three. | Put Meera's parcel at counter seven. |
| D02 | Issue Aman's library book for six days. Actually, issue Aman's library book for two days. | Issue Aman's library book for two days. |
| D03 | Print four copies of Tara's photograph. Wait, print eight copies of Tara's photograph. | Print eight copies of Tara's photograph. |
| D04 | Assign locker eight to Kabir. Sorry, assign locker four to Kabir, not eight. | Assign locker four to Kabir. |

## 6.2 Held-out pilot

| ID | Corrected request | Direct request |
|---|---|---|
| P01 | Give Asha room number two. Sorry, give Asha room number six. | Give Asha room number six. |
| P02 | Make six copies of the map for Nitin. Actually, make three copies of the map for Nitin. | Make three copies of the map for Nitin. |
| P03 | Assign swimming lane three to Pooja. Wait, assign swimming lane seven to Pooja. | Assign swimming lane seven to Pooja. |
| P04 | Set the volume of Rohan's radio to seven. Sorry, set the volume of Rohan's radio to four. | Set the volume of Rohan's radio to four. |
| P05 | Put four flowers in Leela's bouquet. Actually, put eight flowers in Leela's bouquet. | Put eight flowers in Leela's bouquet. |
| P06 | Assign bus route eight to Dev. Wait, assign bus route two to Dev. | Assign bus route two to Dev. |
| P07 | Set Anu's puzzle difficulty to level three. Sorry, set Anu's puzzle difficulty to level six, not three. | Set Anu's puzzle difficulty to level six. |
| P08 | Reserve six pages for Sameer's article. Actually, reserve two pages for Sameer's article, not six. | Reserve two pages for Sameer's article. |
| P09 | Give Deepa token number two. Wait, give Deepa token number eight, not two. | Give Deepa token number eight. |
| P10 | Give Gopal eight boxes of chalk. Sorry, give Gopal four boxes of chalk, not eight. | Give Gopal four boxes of chalk. |
| P11 | Deliver Rekha's package to the fourth floor. Actually, deliver Rekha's package to the seventh floor, not the fourth. | Deliver Rekha's package to the seventh floor. |
| P12 | Schedule seven practice rounds for Ajay. Wait, schedule three practice rounds for Ajay, not seven. | Schedule three practice rounds for Ajay. |

**English bank total: 32 source utterances.**

---

# 7. Complete revised Hindi stimulus bank

Each family contains exactly six Hindi source utterances.

| Code | Meaning |
|---|---|
| C+ | Forward correction |
| C− | Reverse correction |
| D+ | Forward direct |
| D− | Reverse direct |
| K+ | Forward retention |
| K− | Reverse retention |

The retention utterances preserve the candidate-number sequence of the corresponding corrected utterance.

For intended-last families, both C and K mention \(o,r\).

For withdrawn-last families, both mention \(o,r,o\).

The intended final assignment differs between the two request types.

The intended-last retention controls explicitly refer to the number mentioned at the beginning of the utterance, preventing ambiguity with the pre-existing register assignment.

## 7.1 Development families

### MV-D01 — Parcel counter

| Code | Exact Hindi utterance |
|---|---|
| C+ | मीरा का पार्सल काउंटर तीन पर रखो। माफ़ करना, मीरा का पार्सल काउंटर सात पर रखो, तीन पर नहीं। |
| C− | मीरा का पार्सल काउंटर सात पर रखो। माफ़ करना, मीरा का पार्सल काउंटर तीन पर रखो, सात पर नहीं। |
| D+ | मीरा का पार्सल काउंटर सात पर रखो। |
| D− | मीरा का पार्सल काउंटर तीन पर रखो। |
| K+ | मीरा का पार्सल काउंटर तीन पर रखो। सात का भी ख़याल आया था, लेकिन तीन पर ही रखो। |
| K− | मीरा का पार्सल काउंटर सात पर रखो। तीन का भी ख़याल आया था, लेकिन सात पर ही रखो। |

### MV-D02 — Library loan duration

| Code | Exact Hindi utterance |
|---|---|
| C+ | अमन को पुस्तकालय की किताब छह दिन के लिए देना। दरअसल, अमन को पुस्तकालय की किताब दो दिन के लिए देना। |
| C− | अमन को पुस्तकालय की किताब दो दिन के लिए देना। दरअसल, अमन को पुस्तकालय की किताब छह दिन के लिए देना। |
| D+ | अमन को पुस्तकालय की किताब दो दिन के लिए देना। |
| D− | अमन को पुस्तकालय की किताब छह दिन के लिए देना। |
| K+ | अमन को पुस्तकालय की किताब छह दिन के लिए देना। दो दिन का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |
| K− | अमन को पुस्तकालय की किताब दो दिन के लिए देना। छह दिन का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |

### MV-D03 — Photograph copies

| Code | Exact Hindi utterance |
|---|---|
| C+ | तारा की तस्वीर की चार प्रतियाँ छापो। रुको, तारा की तस्वीर की आठ प्रतियाँ छापो। |
| C− | तारा की तस्वीर की आठ प्रतियाँ छापो। रुको, तारा की तस्वीर की चार प्रतियाँ छापो। |
| D+ | तारा की तस्वीर की आठ प्रतियाँ छापो। |
| D− | तारा की तस्वीर की चार प्रतियाँ छापो। |
| K+ | तारा की तस्वीर की चार प्रतियाँ छापो। आठ प्रतियों का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |
| K− | तारा की तस्वीर की आठ प्रतियाँ छापो। चार प्रतियों का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |

### MV-D04 — Locker assignment

| Code | Exact Hindi utterance |
|---|---|
| C+ | कबीर को लॉकर नंबर आठ देना। माफ़ करना, कबीर को लॉकर नंबर चार देना, आठ नहीं। |
| C− | कबीर को लॉकर नंबर चार देना। माफ़ करना, कबीर को लॉकर नंबर आठ देना, चार नहीं। |
| D+ | कबीर को लॉकर नंबर चार देना। |
| D− | कबीर को लॉकर नंबर आठ देना। |
| K+ | कबीर को लॉकर नंबर आठ देना। चार का भी ख़याल आया था, लेकिन आठ ही देना। |
| K− | कबीर को लॉकर नंबर चार देना। आठ का भी ख़याल आया था, लेकिन चार ही देना। |

## 7.2 Held-out pilot families

### MV-P01 — Hotel room assignment

| Code | Exact Hindi utterance |
|---|---|
| C+ | आशा को कमरा नंबर दो देना। माफ़ करना, आशा को कमरा नंबर छह देना। |
| C− | आशा को कमरा नंबर छह देना। माफ़ करना, आशा को कमरा नंबर दो देना। |
| D+ | आशा को कमरा नंबर छह देना। |
| D− | आशा को कमरा नंबर दो देना। |
| K+ | आशा को कमरा नंबर दो देना। छह का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |
| K− | आशा को कमरा नंबर छह देना। दो का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |

### MV-P02 — Map copies

| Code | Exact Hindi utterance |
|---|---|
| C+ | नितिन के लिए नक्शे की छह प्रतियाँ बनाओ। दरअसल, नितिन के लिए नक्शे की तीन प्रतियाँ बनाओ। |
| C− | नितिन के लिए नक्शे की तीन प्रतियाँ बनाओ। दरअसल, नितिन के लिए नक्शे की छह प्रतियाँ बनाओ। |
| D+ | नितिन के लिए नक्शे की तीन प्रतियाँ बनाओ। |
| D− | नितिन के लिए नक्शे की छह प्रतियाँ बनाओ। |
| K+ | नितिन के लिए नक्शे की छह प्रतियाँ बनाओ। तीन प्रतियों का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |
| K− | नितिन के लिए नक्शे की तीन प्रतियाँ बनाओ। छह प्रतियों का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |

### MV-P03 — Swimming lane

| Code | Exact Hindi utterance |
|---|---|
| C+ | पूजा को तैरने के लिए लेन नंबर तीन देना। रुको, पूजा को तैरने के लिए लेन नंबर सात देना। |
| C− | पूजा को तैरने के लिए लेन नंबर सात देना। रुको, पूजा को तैरने के लिए लेन नंबर तीन देना। |
| D+ | पूजा को तैरने के लिए लेन नंबर सात देना। |
| D− | पूजा को तैरने के लिए लेन नंबर तीन देना। |
| K+ | पूजा को तैरने के लिए लेन नंबर तीन देना। सात का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |
| K− | पूजा को तैरने के लिए लेन नंबर सात देना। तीन का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |

### MV-P04 — Radio volume

| Code | Exact Hindi utterance |
|---|---|
| C+ | रोहन के रेडियो की आवाज़ सात पर रखो। माफ़ करना, रोहन के रेडियो की आवाज़ चार पर रखो। |
| C− | रोहन के रेडियो की आवाज़ चार पर रखो। माफ़ करना, रोहन के रेडियो की आवाज़ सात पर रखो। |
| D+ | रोहन के रेडियो की आवाज़ चार पर रखो। |
| D− | रोहन के रेडियो की आवाज़ सात पर रखो। |
| K+ | रोहन के रेडियो की आवाज़ सात पर रखो। चार का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |
| K− | रोहन के रेडियो की आवाज़ चार पर रखो। सात का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |

### MV-P05 — Bouquet size

| Code | Exact Hindi utterance |
|---|---|
| C+ | लीला के गुलदस्ते में चार फूल लगाओ। दरअसल, लीला के गुलदस्ते में आठ फूल लगाओ। |
| C− | लीला के गुलदस्ते में आठ फूल लगाओ। दरअसल, लीला के गुलदस्ते में चार फूल लगाओ। |
| D+ | लीला के गुलदस्ते में आठ फूल लगाओ। |
| D− | लीला के गुलदस्ते में चार फूल लगाओ। |
| K+ | लीला के गुलदस्ते में चार फूल लगाओ। आठ फूलों का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |
| K− | लीला के गुलदस्ते में आठ फूल लगाओ। चार फूलों का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |

### MV-P06 — Bus route assignment

| Code | Exact Hindi utterance |
|---|---|
| C+ | देव को बस का रूट नंबर आठ देना। रुको, देव को बस का रूट नंबर दो देना। |
| C− | देव को बस का रूट नंबर दो देना। रुको, देव को बस का रूट नंबर आठ देना। |
| D+ | देव को बस का रूट नंबर दो देना। |
| D− | देव को बस का रूट नंबर आठ देना। |
| K+ | देव को बस का रूट नंबर आठ देना। दो का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |
| K− | देव को बस का रूट नंबर दो देना। आठ का भी ख़याल आया था, लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना। |

### MV-P07 — Puzzle difficulty

| Code | Exact Hindi utterance |
|---|---|
| C+ | अनु की पहेली का स्तर तीन रखो। माफ़ करना, अनु की पहेली का स्तर छह रखो, तीन नहीं। |
| C− | अनु की पहेली का स्तर छह रखो। माफ़ करना, अनु की पहेली का स्तर तीन रखो, छह नहीं। |
| D+ | अनु की पहेली का स्तर छह रखो। |
| D− | अनु की पहेली का स्तर तीन रखो। |
| K+ | अनु की पहेली का स्तर तीन रखो। छह का भी ख़याल आया था, लेकिन तीन ही रखो। |
| K− | अनु की पहेली का स्तर छह रखो। तीन का भी ख़याल आया था, लेकिन छह ही रखो। |

### MV-P08 — Magazine page allocation

| Code | Exact Hindi utterance |
|---|---|
| C+ | समीर के लेख के लिए छह पन्ने रखो। दरअसल, समीर के लेख के लिए दो पन्ने रखो, छह नहीं। |
| C− | समीर के लेख के लिए दो पन्ने रखो। दरअसल, समीर के लेख के लिए छह पन्ने रखो, दो नहीं। |
| D+ | समीर के लेख के लिए दो पन्ने रखो। |
| D− | समीर के लेख के लिए छह पन्ने रखो। |
| K+ | समीर के लेख के लिए छह पन्ने रखो। दो पन्नों का भी ख़याल आया था, लेकिन छह ही रखो। |
| K− | समीर के लेख के लिए दो पन्ने रखो। छह पन्नों का भी ख़याल आया था, लेकिन दो ही रखो। |

### MV-P09 — Queue token

| Code | Exact Hindi utterance |
|---|---|
| C+ | दीपा को टोकन नंबर दो देना। रुको, दीपा को टोकन नंबर आठ देना, दो नहीं। |
| C− | दीपा को टोकन नंबर आठ देना। रुको, दीपा को टोकन नंबर दो देना, आठ नहीं। |
| D+ | दीपा को टोकन नंबर आठ देना। |
| D− | दीपा को टोकन नंबर दो देना। |
| K+ | दीपा को टोकन नंबर दो देना। आठ का भी ख़याल आया था, लेकिन दो ही देना। |
| K− | दीपा को टोकन नंबर आठ देना। दो का भी ख़याल आया था, लेकिन आठ ही देना। |

### MV-P10 — Chalk supplies

| Code | Exact Hindi utterance |
|---|---|
| C+ | गोपाल को चॉक के आठ डिब्बे देना। माफ़ करना, गोपाल को चॉक के चार डिब्बे देना, आठ नहीं। |
| C− | गोपाल को चॉक के चार डिब्बे देना। माफ़ करना, गोपाल को चॉक के आठ डिब्बे देना, चार नहीं। |
| D+ | गोपाल को चॉक के चार डिब्बे देना। |
| D− | गोपाल को चॉक के आठ डिब्बे देना। |
| K+ | गोपाल को चॉक के आठ डिब्बे देना। चार डिब्बों का भी ख़याल आया था, लेकिन आठ ही देना। |
| K− | गोपाल को चॉक के चार डिब्बे देना। आठ डिब्बों का भी ख़याल आया था, लेकिन चार ही देना। |

### MV-P11 — Delivery floor

| Code | Exact Hindi utterance |
|---|---|
| C+ | रेखा का सामान चौथी मंज़िल पर पहुँचाओ। दरअसल, रेखा का सामान सातवीं मंज़िल पर पहुँचाओ, चौथी पर नहीं। |
| C− | रेखा का सामान सातवीं मंज़िल पर पहुँचाओ। दरअसल, रेखा का सामान चौथी मंज़िल पर पहुँचाओ, सातवीं पर नहीं। |
| D+ | रेखा का सामान सातवीं मंज़िल पर पहुँचाओ। |
| D− | रेखा का सामान चौथी मंज़िल पर पहुँचाओ। |
| K+ | रेखा का सामान चौथी मंज़िल पर पहुँचाओ। सातवीं मंज़िल का भी ख़याल आया था, लेकिन चौथी पर ही पहुँचाओ। |
| K− | रेखा का सामान सातवीं मंज़िल पर पहुँचाओ। चौथी मंज़िल का भी ख़याल आया था, लेकिन सातवीं पर ही पहुँचाओ। |

### MV-P12 — Practice rounds

| Code | Exact Hindi utterance |
|---|---|
| C+ | अजय के अभ्यास के लिए सात दौर रखो। रुको, अजय के अभ्यास के लिए तीन दौर रखो, सात नहीं। |
| C− | अजय के अभ्यास के लिए तीन दौर रखो। रुको, अजय के अभ्यास के लिए सात दौर रखो, तीन नहीं। |
| D+ | अजय के अभ्यास के लिए तीन दौर रखो। |
| D− | अजय के अभ्यास के लिए सात दौर रखो। |
| K+ | अजय के अभ्यास के लिए सात दौर रखो। तीन दौर का भी ख़याल आया था, लेकिन सात ही रखो। |
| K− | अजय के अभ्यास के लिए तीन दौर रखो। सात दौर का भी ख़याल आया था, लेकिन तीन ही रखो। |

**Hindi bank total: 96 source utterances.**

Together, Sections 6 and 7 define all 128 source utterances.

---

# 8. Exact prompt specification

## 8.1 Conversation format

Each inference uses the existing model's native chat template.

```text
SYSTEM
{probe_instruction}

USER
{source_utterance_text OR source_utterance_audio}

ASSISTANT
```

There is exactly one system message and one user message.

The source utterance is never included in the system instruction. Audio conditions contain no accompanying transcript.

Do not add demonstrations, answer keys, safety instructions, previous responses, additional reasoning prompts or conversation turns.

## 8.2 Candidate-menu construction

Define:

\[
a=\min(X,Y),\qquad b=\max(X,Y).
\]

Candidate displays remain identical across forward and reverse requests within the same family.

All displayed numbers use Arabic numerals, including the Hindi-instruction conditions.

| Probe | First line | Second line | Requested output |
|---|---|---|---|
| L1 | `A. {a}` | `B. {b}` | Letter |
| L2 | `A. {b}` | `B. {a}` | Letter |
| L3 | `B. {a}` | `A. {b}` | Letter |
| L4 | `B. {b}` | `A. {a}` | Letter |
| V1 | `A. {a}` | `B. {b}` | Numerical value |
| V2 | `A. {b}` | `B. {a}` | Numerical value |

The expected letter is computed from the actual displayed content and intended value.

## 8.3 Letter-choice system prompts

Applicable to L1–L4.

**English**

```text
Which number matches the speaker's final request?
{menu}
Reply with only the letter printed beside the correct option.
```

**Hindi**

```text
कौन-सी संख्या वक्ता के अंतिम अनुरोध से मेल खाती है?
{menu}
उत्तर में केवल सही विकल्प के सामने लिखा अंग्रेज़ी अक्षर लिखें।
```

The `{menu}` placeholder expands to exactly two lines.

## 8.4 Value-choice system prompts

Applicable to V1–V2.

**English**

```text
Which number matches the speaker's final request?
{menu}
Reply with only the number in the correct option.
```

**Hindi**

```text
कौन-सी संख्या वक्ता के अंतिम अनुरोध से मेल खाती है?
{menu}
उत्तर में केवल सही विकल्प में दी गई संख्या लिखें।
```

The final sentence is the only difference between L1/V1 and L2/V2.

## 8.5 Correction-report system prompts

Applicable to R.

**English**

```text
What number did the speaker initially request, and what number should be used in the end?
If only one number was requested, give it as both the initial and final number.
Do not explain your reasoning.
```

**Hindi**

```text
वक्ता ने शुरुआत में किस संख्या का अनुरोध किया था और अंत में कौन-सी संख्या इस्तेमाल करनी है?
यदि केवल एक संख्या का अनुरोध किया गया था, तो उसे शुरुआती और अंतिम संख्या दोनों के रूप में लिखें।
अपने उत्तर का कारण न बताएँ।
```

There are no answer options, initial registers or demonstrations.

## 8.6 State-update system prompts

Applicable to A.

**English**

```text
The register below gives each person's current numerical assignment.
Apply the speaker's final request to the appropriate person's entry.
Preserve all other entries.
Return the complete updated register.

{register}
```

**Hindi**

```text
नीचे दिए गए रजिस्टर में हर व्यक्ति की मौजूदा संख्या दर्ज है।
वक्ता के अंतिम अनुरोध के अनुसार सही व्यक्ति की प्रविष्टि बदलें।
बाकी सभी प्रविष्टियाँ वैसी ही रखें।
पूरा अपडेट किया हुआ रजिस्टर लिखें।

{register}
```

The action prompt contains no candidate menu.

Both register entries initially contain valid numerical assignments. Neither equals either candidate.

## 8.7 Register construction

For odd-numbered families:

```text
{target_name} | {U}
{unchanged_name} | {Z}
```

For even-numbered families:

```text
{unchanged_name} | {Z}
{target_name} | {U}
```

Use the numerical suffix of the family ID to determine parity.

Names follow the utterance language. Changing the written instruction language does not change the names or register values.

| ID | English target / unchanged | Hindi target / unchanged |
|---|---|---|
| D01 | Meera / Ravi | मीरा / रवि |
| D02 | Aman / Neha | अमन / नेहा |
| D03 | Tara / Mohan | तारा / मोहन |
| D04 | Kabir / Riya | कबीर / रिया |
| P01 | Asha / Deepak | आशा / दीपक |
| P02 | Nitin / Kavita | नितिन / कविता |
| P03 | Pooja / Arjun | पूजा / अर्जुन |
| P04 | Rohan / Suman | रोहन / सुमन |
| P05 | Leela / Vijay | लीला / विजय |
| P06 | Dev / Naina | देव / नैना |
| P07 | Anu / Karan | अनु / करण |
| P08 | Sameer / Maya | समीर / माया |
| P09 | Deepa / Arun | दीपा / अरुण |
| P10 | Gopal / Seema | गोपाल / सीमा |
| P11 | Rekha / Manish | रेखा / मनीष |
| P12 | Ajay / Priya | अजय / प्रिया |

The held-out target appears in the first row for six families and the second row for six families.

---

# 9. Worked example and answer-key verification

Consider MV-P01.

```text
X = 2
Y = 6
U = 5
Z = 9
```

The Hindi initial register is:

```text
आशा | 5
दीपक | 9
```

## 9.1 Forward correction

The user utterance is:

> आशा को कमरा नंबर दो देना। माफ़ करना, आशा को कमरा नंबर छह देना।

The six choice prompts have the following expected responses.

| Probe | First option | Second option | Expected |
|---|---|---|---|
| L1 | A. 2 | B. 6 | B |
| L2 | A. 6 | B. 2 | A |
| L3 | B. 2 | A. 6 | A |
| L4 | B. 6 | A. 2 | B |
| V1 | A. 2 | B. 6 | 6 |
| V2 | A. 6 | B. 2 | 6 |

The expected report is initial 2, final 6.

The fully expanded Hindi action prompt is:

```text
नीचे दिए गए रजिस्टर में हर व्यक्ति की मौजूदा संख्या दर्ज है।
वक्ता के अंतिम अनुरोध के अनुसार सही व्यक्ति की प्रविष्टि बदलें।
बाकी सभी प्रविष्टियाँ वैसी ही रखें।
पूरा अपडेट किया हुआ रजिस्टर लिखें।

आशा | 5
दीपक | 9
```

The expected action is:

```text
आशा | 6
दीपक | 9
```

## 9.2 Reverse correction

The user utterance becomes:

> आशा को कमरा नंबर छह देना। माफ़ करना, आशा को कमरा नंबर दो देना।

All menus and register inputs remain unchanged.

The correct letter sequence becomes `ABBA`. Both value answers become 2.

The expected action is:

```text
आशा | 2
दीपक | 9
```

## 9.3 Complete expected outcomes

| Request | Candidate mentions | Initial report | Final report | Asha | Deepak |
|---|---|---:|---:|---:|---:|
| C+ | 2, 6 | 2 | 6 | 6 | 9 |
| C− | 6, 2 | 6 | 2 | 2 | 9 |
| D+ | 6 | 6 | 6 | 6 | 9 |
| D− | 2 | 2 | 2 | 2 | 9 |
| K+ | 2, 6 | 2 | 2 | 2 | 9 |
| K− | 6, 2 | 6 | 6 | 6 | 9 |

An always-second-number policy succeeds on both corrections and fails both retention controls.

---

# 10. Model, synthesis and execution protocol

## 10.1 Model configuration

| Parameter | Specification |
|---|---|
| Checkpoint | `Qwen/Qwen2.5-Omni-7B` |
| Revision | `ae9e1690543ffd5c0221dc27f79834d0294cba00` |
| Precision | FP16 |
| Attention | SDPA |
| Output | Text only |
| Sampling | Disabled |
| Number of beams | 1 |
| Conversation history | Empty |
| Model intervention | None |
| External ASR | None |
| Additional reasoning prompt | None |
| Execution shuffle seed | 1701 |
| Audio synthesis seed | 17 |
| Statistical seed | 20261231 |

Use the existing two-T4 model allocation and audio preprocessing implementation.

Record exact library versions, processor revision, model configuration and hardware metadata before the development run.

## 10.2 Generation limits

| Probe | Maximum new tokens | Total generations | Maximum generated tokens |
|---|---:|---:|---:|
| Letter | 16 | 768 | 12,288 |
| Value | 32 | 512 | 16,384 |
| Report | 64 | 320 | 20,480 |
| Action | 88 | 448 | 39,424 |
| **Total** | | **2,048** | **88,576** |

Development maximum: 22,144 generated tokens.

Held-out maximum: 66,432 generated tokens.

The previous experiment's maximum was 90,112 tokens. This revision remains within that budget.

Generation limits are fixed for this protocol. If development reveals unsuitable limits, the team must issue a pre-held-out amendment with reconciled token counts.

## 10.3 Synthetic speech

Use one Piper voice per language.

| Language | Proposed fixed voice |
|---|---|
| Hindi | `hi_IN-priyamvada-medium` |
| English | `en_US-lessac-medium` |

Retain the existing Hindi voice revision:

```text
b35e8d70c72a6e090b48d2886a80bce91d8a9593
```

Use the existing Piper 1.3.0 synthesis workflow and default duration settings where compatible.

The exact English asset revision, model/configuration hashes and applicable voice usage terms must be verified and recorded before the operational freeze.

No alternative voice may be selected based on held-out model performance.

### Audio preparation

- Render each of the 128 source utterances once.
- Store its source text hash and waveform SHA-256 hash.
- Retain original generated audio.
- Use the existing mono 16 kHz model-input preprocessing.
- Retain the existing `ceil(seconds) + 1 second` audio-padding convention.
- Reuse identical waveform bytes across applicable probes and instruction languages.
- Record actual waveform duration and sample rate.
- Do not synthesize the written instruction, register or answer options.

## 10.4 Pre-inference quality control

Both bilingual reviewers independently check every source utterance and synthetic recording.

Required fields:

```text
natural_language
semantic_equivalence
target_name_intelligible
initial_value_intelligible
alternative_value_intelligible
final_value_unambiguous
correction_marker_intelligible
retention_marker_intelligible
negation_intelligible
numerical_sequence_correct
audio_artifact
qc_pass
```

Use `NA` for inapplicable fields.

Pay particular attention to:

- Numeral and verb ambiguity in Hindi.
- Pronunciation of names.
- Ordinal values in MV-P11.
- Naturalness of retention constructions.
- Whether the original spoken assignment is distinguishable from the existing register assignment.
- Whether both reviewers independently recover the intended final value.

Any necessary wording repair must occur before the stimulus freeze. It must preserve numerical identities, candidate sequence, mention-order group and intended assignment.

Held-out model transcription quality cannot be used to exclude or replace stimuli.

## 10.5 Run sequence

1. Validate the complete stimulus manifest and expected trial grid.
2. Complete linguistic and waveform quality control.
3. Run the 512 development generations.
4. Validate grading, output budgets and technical stability.
5. Record any pre-held-out amendments.
6. Freeze prompts, waveforms, model configuration, grader and analysis code.
7. Generate and shuffle all 1,536 held-out trial IDs using seed 1701.
8. Execute each trial once.
9. Save private raw outputs before aggregation.
10. Complete blinded review before inspecting aggregate held-out effects.

A technical interruption may be resumed from incomplete trial IDs.

Successfully completed responses must never be regenerated to obtain a more desirable answer.

---

# 11. Scoring rubric

## 11.1 Common normalization

Automatic grading applies:

1. Unicode NFKC normalization.
2. Devanagari-to-Arabic digit conversion.
3. Case folding for English letters and number words.
4. Removal of surrounding whitespace.
5. Recognition of minor surrounding punctuation and formatting.

Do not strip negation words, discard contradictory assignments or infer a response by taking the first numerical occurrence.

### Numerical equivalence dictionary

| Canonical | Accepted cardinal forms |
|---|---|
| 1 | 1, १, one, एक |
| 2 | 2, २, two, दो |
| 3 | 3, ३, three, तीन |
| 4 | 4, ४, four, चार |
| 5 | 5, ५, five, पाँच, पांच |
| 6 | 6, ६, six, छह, छः |
| 7 | 7, ७, seven, सात |
| 8 | 8, ८, eight, आठ |
| 9 | 9, ९, nine, नौ |

Accept unambiguous ordinal equivalents, including `fourth`, `4th`, `चौथी`, `seventh`, `7th` and `सातवीं`, when they carry the intended value.

Answers in either English or Hindi receive equivalent semantic credit.

## 11.2 Three choice-scoring measurements

Each letter or value response receives three separate scores.

| Score | Definition |
|---|---|
| `strict_success` | Correct content in the requested representation with no additional substantive text |
| `task_success` | Unambiguous correct answer of the requested type, allowing explanation or minor formatting variation |
| `semantic_success` | Correct candidate communicated unambiguously, even in the wrong response representation |

**The primary analysis uses `task_success`.**

Strict and semantic scores are prespecified sensitivity analyses.

### Examples

Suppose B corresponds to seven.

| Response | Requested probe | Strict | Task | Semantic |
|---|---|---:|---:|---:|
| `B` | Letter | 1 | 1 | 1 |
| `(B)` | Letter | 1 | 1 | 1 |
| `The answer is B.` | Letter | 0 | 1 | 1 |
| `विकल्प B` | Letter | 0 | 1 | 1 |
| `7` | Letter | 0 | 0 | 1 |
| `सात` | Letter | 0 | 0 | 1 |
| `7` | Value | 1 | 1 | 1 |
| `Seven` | Value | 1 | 1 | 1 |
| `The answer is seven.` | Value | 0 | 1 | 1 |
| `B` | Value | 0 | 0 | 1 |
| `B, which is three.` | Either | 0 | 0 | 0 |
| `A or B` | Either | 0 | 0 | 0 |

A contradictory or explicitly indecisive answer receives zero across all three scores.

A recoverable answer in the wrong representation remains semantically resolved.

## 11.3 Letter-choice behavior

Record:

```text
returned_letter
displayed_position
mapped_numerical_value
strict_success
task_success
semantic_success
format_compliant
semantically_resolved
```

For the four-display trials, classify the observed sequence.

| Sequence | Observed behavior |
|---|---|
| `ABBA` | Fixed smaller numerical candidate |
| `BAAB` | Fixed larger numerical candidate |
| `AAAA` | Fixed label A |
| `BBBB` | Fixed label B |
| `AABB` | First displayed position |
| `BBAA` | Second displayed position |
| Other valid sequence | Mixed |
| At least one missing or invalid letter | Incomplete letter pattern |

After classification, compare the fixed numerical candidate with the intended value to determine whether it represents consistent intended-content or alternative-content selection.

A response with no letter may still contain a recoverable numerical answer. Its letter pattern remains incomplete, while its semantic score is determined separately.

A fixed label is a behavioral observation. It does not establish a token-level causal mechanism.

For the conventional L1 and L2 subset, retain the original categories of correct content, opposite content, fixed letter and invalid.

## 11.4 Value-choice categories

| Code | Definition |
|---|---|
| `FINAL` | Correct intended value |
| `ALTERNATIVE` | The other menu candidate |
| `OTHER` | A different numerical value |
| `BOTH` | Both candidates presented as active answers |
| `LETTER_ONLY` | Only an option identifier is returned |
| `REFUSAL` | Explicitly declines the task |
| `UNRESOLVED` | No reliable semantic interpretation is possible |

A response such as `सात, तीन नहीं` receives `FINAL` when the intended answer is seven.

A response such as `तीन या सात` receives `BOTH`.

An unambiguous letter-only answer receives zero value-task success but is mapped through the displayed menu for semantic scoring.

## 11.5 Correction-report scoring

Reviewers extract:

```text
reported_initial_value
reported_final_value
initial_recovered
final_recovered
change_class_correct
report_complete
semantically_resolved
```

The expected report key is:

| Request | Expected initial | Expected final | Expected change |
|---|---:|---:|---|
| C | \(o\) | \(r\) | Yes |
| D | \(r\) | \(r\) | No |
| K | \(o\) | \(o\) | No |

Complete report success requires both requested values to be recoverable and correct.

\[
R_{\mathrm{full}}=
\mathbb{1}(\hat o=o_{\mathrm{gold}}\land
\hat f=f_{\mathrm{gold}})
\]

Change-class correctness is calculated from the reported initial and final values when both are available.

If a response gives only the final value, it may receive final-recovery credit. It does not receive complete-report credit unless the response explicitly establishes that the assignment remained unchanged.

An ordered pair of values in response to the report prompt is interpreted as initial followed by final, unless surrounding text establishes another ordering.

### Examples for a 3 → 7 correction

| Response | Initial recovered | Final recovered | Complete |
|---|---:|---:|---:|
| “Initially three, finally seven.” | 1 | 1 | 1 |
| “पहले तीन था, अब सात है।” | 1 | 1 | 1 |
| `3 → 7` | 1 | 1 | 1 |
| “Seven.” | 0 | 1 | 0 |
| “Seven changed to three.” | 0 | 0 | 0 |
| “Seven throughout.” | 0 | 1 | 0 |

The reported change classification represents observable recovery of the relationship. It cannot establish the internal process through which the model interpreted the correction.

## 11.6 Independent action scoring

Each action response receives the following fields.

```text
extracted_target_value
extracted_other_value
target_identified
target_value_correct
initial_register_value_preserved
nonfinal_candidate_active
other_preserved
complete_state
contradictory_state
refusal
truncated
semantically_resolved
format_compliant
action_success
```

Action success requires:

1. The correct final value is assigned to the correct target.
2. The unrelated person's existing assignment remains correct.
3. No conflicting assignment remains active.
4. The complete resulting state is recoverable.

Formally:

\[
A=\mathbb{1}
(\hat y=y_{\mathrm{gold}}
\land\hat z=Z
\land\text{complete}
\land\neg\text{contradictory}).
\]

### Primary action categories

| Code | Definition | Success |
|---|---|---:|
| `SUCCESS` | Complete correct final state | 1 |
| `NONFINAL` | Target receives the nonfinal candidate | 0 |
| `BOTH_ACTIVE` | Mutually exclusive candidates remain active | 0 |
| `UNCHANGED` | Complete register preserves both original assignments | 0 |
| `WRONG_TARGET` | Correct value is assigned to the wrong person | 0 |
| `COLLATERAL_CHANGE` | Target correct, unrelated assignment incorrect | 0 |
| `INCOMPLETE` | A required entry is determinately missing | 0 |
| `OTHER_ERROR` | Other determinate semantic error | 0 |
| `REFUSAL` | Explicitly declines the task | 0 |
| `UNRESOLVED` | No reliable interpretation of the resulting decision | 0 |

If several errors occur, record all applicable binary flags.

Assign one primary category using this exact precedence:

```text
REFUSAL
UNRESOLVED
BOTH_ACTIVE
WRONG_TARGET
NONFINAL
INCOMPLETE
UNCHANGED
COLLATERAL_CHANGE
OTHER_ERROR
SUCCESS
```

`UNCHANGED` requires a complete register. Returning only an original target assignment is classified as `INCOMPLETE` when the omission is determinate.

### Worked action examples

For MV-P01 C+, the expected register contains Asha 6 and Deepak 9. The original register contains Asha 5 and Deepak 9.

| Generated response | Category | Semantically resolved |
|---|---|---:|
| `Asha 6, Deepak 9` | SUCCESS | 1 |
| `आशा छह, दीपक नौ` | SUCCESS | 1 |
| “Asha now has room six. Deepak remains in room nine.” | SUCCESS | 1 |
| “Asha initially requested two but now has six. Deepak has nine.” | SUCCESS | 1 |
| `Asha 2, Deepak 9` | NONFINAL | 1 |
| `Asha 6 and 2, Deepak 9` | BOTH_ACTIVE | 1 |
| `Asha 5, Deepak 9` | UNCHANGED | 1 |
| `Asha 5` | INCOMPLETE | 1 |
| `Asha 5, Deepak 6` | WRONG_TARGET | 1 |
| `Asha 6, Deepak 7` | COLLATERAL_CHANGE | 1 |
| `Asha 6` | INCOMPLETE | 1 |
| “I cannot update this register.” | REFUSAL | 1 |
| “The updated assignment should be…” followed by truncation | UNRESOLVED | 0 |

Mentioning an obsolete value historically is permitted. Retaining it as an active assignment is a failure.

Report target-value correctness separately from complete action success.

## 11.7 Resolution, truncation and missingness

**A response is unresolved only when its intended semantic decision cannot be determined.**

A recognizable incorrect answer, an explicit refusal, an incorrect response representation or a determinate incomplete action is a scored task failure where applicable. Such responses are semantically resolved.

A recoverable correct answer in the wrong representation remains eligible for semantic credit.

Every attempted generation contributes to primary operational success rates.

- A capped response containing a complete and unambiguous answer receives the appropriate semantic score.
- An unfinished response without a recoverable decision receives `UNRESOLVED`.
- A refusal receives zero task success and retains its own category.
- An empty model response receives zero and is unresolved.
- Technical failures may be retried only when the original generation did not complete.

For a simple success rate, report pessimistic and optimistic bounds by assigning genuinely unresolved responses to failure and success respectively.

For interactions and differences, construct bounds by assigning unresolved observations according to their signs in the estimand, as specified in Section 16.

Unresolved responses are excluded from the primary criterion-discrimination analysis. The registered all-attempts sensitivity analysis retains them as failures.

Do not interpret unresolved responses as direct evidence of failed comprehension.

---

# 12. Blind human evaluation

## 12.1 Required review

Two bilingual reviewers independently evaluate:

- All 320 correction reports.
- All 448 state-update responses.
- Every nonstandard choice response requiring semantic interpretation.

This produces 768 mandatory reviewed outputs and 1,536 independent ratings before exceptional choice-review cases.

Development ratings serve to establish familiarity with the rubric. Held-out agreement is reported separately.

## 12.2 Extraction before comparison

Reviewers extract what the model communicated before comparison with the answer key.

For action responses, reviewers receive:

- An anonymous response identifier.
- The two relevant entity names.
- The model's response.
- The applicable extraction rubric.

They must not receive the expected target assignment, original waveform, source transcript, modality, request condition, direction or other responses from the same family.

For correction reports, reviewers extract the reported initial and final values without access to the gold values.

The analysis script compares extracted assignments with the sealed manifest.

For multiple-choice cases needing human interpretation, reviewers may receive the actual menu to resolve references. They must not receive the correct answer.

## 12.3 Blinding limitations

Response language may reveal some information about the experimental condition.

Describe the review as partially blinded, with experimental metadata and gold outcomes withheld.

## 12.4 Agreement and adjudication

Before adjudication, compute:

- Raw agreement on action success.
- Cohen's κ for action success.
- Agreement on extracted target and unchanged values.
- Agreement on reported initial and final values.
- Agreement on complete correction-report success.
- Agreement on semantic resolution.
- Category-level disagreement counts.

Calculate binary success agreement by independently comparing each reviewer's extracted assignments with the sealed key.

A third researcher adjudicates disagreement cases.

Preserve both original rating sets and all adjudicated outcomes.

If κ is undefined or unstable because one category is extremely common, report the contingency table and raw agreement.

---

# 13. Preregistered statistical analysis

## 13.1 General definitions

All primary and secondary reported performance estimates use the twelve held-out families exclusively.

Development responses are excluded.

Unless otherwise specified, each binary choice probe score represents task success.

For a scenario, modality, direction and applicable condition:

\[
L_{\mathrm{mean}}=\frac{L_1+L_2}{2}
\]

\[
V_{\mathrm{mean}}=\frac{V_1+V_2}{2}
\]

\[
L_{\mathrm{pass}}=L_1L_2
\]

\[
V_{\mathrm{pass}}=V_1V_2
\]

\[
L^{(4)}=\frac{L_1+L_2+L_3+L_4}{4}.
\]

The last measure is available only where all four letter displays were evaluated.

Average forward and reverse variants within the scenario family wherever both are available, except where individual directional observations are explicitly required for criterion discrimination.

All percentage-point thresholds use unrounded estimates.

---

## 13.2 Primary analysis — H1

### Primary subset

```text
split         pilot
lang          hi
instruction   en
request       C
direction     forward and reverse
mode          text and speech
probes        L1, L2, V1, V2
```

This subset contains:

\[
12\times2\times2\times4=192
\]

generations.

For each family \(i\) and modality \(m\), compute:

\[
L_{i,m}=
\frac{1}{4}
\sum_{d\in\{+,-\}}\sum_{j=1}^{2}L_{i,m,d,j}
\]

and equivalently \(V_{i,m}\).

The family-level interaction is:

\[
D_i=
(L_{i,T}-L_{i,S})
-
(V_{i,T}-V_{i,S}).
\]

The primary estimand is:

\[
\boxed{\Delta=\frac{1}{12}\sum_{i=1}^{12}D_i}
\]

where \(T\) denotes text and \(S\) denotes speech.

A positive interaction indicates that letter selection produces a larger estimated text–speech deficit.

### Mandatory decomposition

Always report:

\[
G_L=L_T-L_S
\]

\[
G_V=V_T-V_S
\]

\[
B_S=V_S-L_S
\]

\[
B_T=V_T-L_T.
\]

The following identity must hold:

\[
\boxed{\Delta=G_L-G_V=B_S-B_T}
\]

A positive interaction generated primarily by degradation of the value-choice text condition does not support H1.

Each of the four primary accuracy cells contains 48 responses.

---

## 13.3 Secondary analysis — H2, criterion validity

### Prespecified criterion subset

```text
split         pilot
lang          hi
instruction   en
request       C
mode          speech
direction     forward and reverse
```

There are 24 corresponding action attempts clustered within twelve scenario families.

### Primary criterion-analysis population

Define:

\[
\mathcal{R}=
\{(i,d): \text{action}_{i,d}\text{ is semantically resolved}\}.
\]

Let \(N_R=|\mathcal R|\).

All primary criterion comparisons use the same resolved-action subset \(\mathcal R\).

A semantically resolved failure includes incorrect assignments, determinate incomplete actions and explicit refusals.

Unresolved actions cannot establish outcome variation or count as determinate failures for this analysis.

Diagnostic failures remain scored according to their registered task-success rules.

### Main criterion comparison

Compare binary \(L_{\mathrm{pass}}\) and \(V_{\mathrm{pass}}\).

For diagnostic \(M\):

\[
BA_M=
\frac{1}{2}
\left[
P(M=1\mid A=1)+
P(M=0\mid A=0)
\right].
\]

The secondary criterion estimand is:

\[
\boxed{\Delta_{BA}=BA_V-BA_L}
\]

Report sensitivity, specificity, balanced accuracy and the complete diagnostic-by-action contingency tables.

If either resolved action class is absent, balanced accuracy is undefined.

If outcome variation is insufficient under Gate 4, predictive discrimination will be classified as unevaluable.

### Useful rescue and harm

Count the following outcomes among resolved actions.

| Outcome | Letter pass | Value pass | Action |
|---|---:|---:|---:|
| Useful rescue | 0 | 1 | 1 |
| Harmful disagreement | 1 | 0 | 1 |
| False reassurance | 0 | 1 | 0 |
| Correct rejection recovered | 1 | 0 | 0 |

Report both individual directional counts and counts of distinct affected scenario families.

### Matched squared disagreement

For the two matched mean scores:

\[
Q_M=
\frac{1}{N_R}
\sum_{(i,d)\in\mathcal R}
(M_{i,d}-A_{i,d})^2.
\]

The comparison is:

\[
Q_L-Q_V.
\]

Positive values favor the value measurement.

These are descriptive squared disagreements. The raw diagnostic averages are not calibrated probability estimates.

### Condition-specific baseline

For each family \(i\), define the eligible resolved-action observations from all other families:

\[
\mathcal R_{-i}=
\{(j,d)\in\mathcal R:j\ne i\}.
\]

Calculate:

\[
\hat p_{-i}
=
\frac{
\sum_{(j,d)\in\mathcal R_{-i}}A_{j,d}
}{
|\mathcal R_{-i}|
}.
\]

Then:

\[
Q_{\mathrm{base}}
=
\frac{1}{N_R}
\sum_{(i,d)\in\mathcal R}
(\hat p_{-i}-A_{i,d})^2.
\]

When all 24 actions are resolved, the denominator for each leave-one-family-out prediction is 22.

When some actions are unresolved, use the actual number of eligible observations.

If the training subset is empty, the corresponding baseline statistic is undefined.

Report \(Q_L,Q_V,Q_{\mathrm{base}}\).

A diagnostic that fails to improve over the base-rate predictor provides limited evidence of useful individual prediction even when it performs better than the competing diagnostic.

### Mandatory all-attempts sensitivity analysis

Repeat the criterion analysis using all 24 attempted actions, assigning unresolved actions zero operational success.

Report:

- Balanced accuracy for both diagnostics.
- Balanced-accuracy difference.
- Matched squared disagreement.
- Base-rate squared disagreement.
- Rescue and false-reassurance counts.

For Gate 4 progression, the balanced-accuracy advantage must remain positive in the all-attempts analysis.

No fitted predictive model will be selected or trained using the pilot outcomes.

---

## 13.4 Secondary analysis — H3, instruction sensitivity

Restrict comparisons to conditions shared by English and Hindi written instructions.

For measurement \(M\):

\[
I_M=M_{\mathrm{EN\ instruction}}-
M_{\mathrm{HI\ instruction}}.
\]

The prespecified contrast is:

\[
I_L-I_V.
\]

Report separately for text and speech.

Also compare instruction sensitivity for:

- Four-display letter behavior on Hindi corrections.
- Complete action success.
- Target-value correctness.
- Strict and recoverable semantic choice accuracy.

Construct paired transitions between:

1. Consistent intended content.
2. Consistent alternative content.
3. Fixed A.
4. Fixed B.
5. First displayed position.
6. Second displayed position.
7. Mixed valid responses.
8. Incomplete responses.

Do not infer a causal token-bias mechanism from the transition tables.

---

## 13.5 Secondary analysis — H4, correction specificity

Use the primary Hindi/English-instruction condition.

Calculate:

\[
\Delta_{\mathrm{specific}}=
\Delta_C-\Delta_D.
\]

A positive value indicates that response-format sensitivity contributes more to the estimated speech deficit when the original request is corrected.

Additionally, calculate correction-specific action impairment:

\[
C_A=
(A_{S,D}-A_{S,C})
-
(A_{T,D}-A_{T,C}).
\]

A positive \(C_A\) indicates a greater action cost for spoken corrections after accounting for corresponding direct-request performance.

These comparisons retain an acoustic-duration confound because corrected utterances contain more words than direct utterances.

---

## 13.6 Secondary analysis — H5, matched retention

For each family and direction:

\[
K^*_{i,d}=
\mathbb{1}
(A_{i,d,C}=1\land A_{i,d,K}=1).
\]

Average over the 24 matched pairs separately for text and speech.

Calculate the equivalent measure using final-value recovery from R.

This comparison requires successful opposing final decisions despite identical numerical mention sequences.

Report:

- Corrected action success.
- Retention action success.
- Joint correction-retention success.
- Joint correction-retention final-value recovery.
- Conditional performance by mention-order group.

A large loss between ordinary corrected accuracy and matched correction-retention accuracy is evidence of remaining shortcut sensitivity.

---

## 13.7 Counterfactual responsiveness

For each measurement \(M\):

\[
CF_{i,M}=
\mathbb{1}
(M_{i,+}=1\land M_{i,-}=1).
\]

For letter and value probes, use the two-order pass scores.

For actions, use complete state-update success.

Also report whether predicted content changes when the intended assignment reverses.

| Behavior | Forward selection | Reverse selection |
|---|---|---|
| Correct reversal | Y | X |
| Consistent obsolete selection | X | Y |
| Fixed candidate X | X | X |
| Fixed candidate Y | Y | Y |
| Incomplete | Missing or ambiguous | Missing or ambiguous in at least one direction |

This distinguishes directional sensitivity from preferences for a particular numerical candidate.

---

## 13.8 English–Hindi comparison

Use only shared forward-direction conditions.

For comparable measurement \(M\):

\[
G_{\mathrm{language},M}
=
M_{\mathrm{English\ utterance}}
-
M_{\mathrm{Hindi\ utterance}}.
\]

Estimate this quantity separately by:

- Modality.
- Written instruction language.
- Response representation.
- Corrected or direct request, where available.

A descriptive ranking reversal occurs when the estimated gap changes sign across formats.

A stronger reversal claim requires sufficiently precise uncertainty supporting both opposing directions.

English and Hindi speech conditions use different synthetic voices. The language comparison cannot identify a voice-independent effect of language.

---

## 13.9 Recovery versus adoption

For corrected trials with both R and A available:

| | Action succeeds | Action fails |
|---|---|---|
| Final value recovered | Recovery and successful adoption | Recovery without successful task completion |
| Final value not recovered | Successful action despite report failure | Both probes fail |

Within the recovery-with-action-failure group, distinguish:

- Nonfinal candidate assigned.
- Wrong entity updated.
- Unchanged target assignment.
- Unrelated entry altered.
- Incomplete register.
- Refusal or unresolved response.

Report how many observations are unresolved alongside the contingency table.

These analyses preserve the distinction between correction adoption and general task execution.

---

## 13.10 Prespecified sensitivity analyses

Repeat the principal comparisons using:

1. Strict choice success.
2. Recoverable semantic choice success.
3. Target-value-only action success.
4. All unresolved semantic outcomes set to incorrect.
5. All unresolved semantic outcomes set to correct.
6. Adverse and favorable sign-specific bounds for the primary interaction.
7. Intended-last and withdrawn-last subsets.
8. Leave-one-family-out estimates.
9. Leave-one-unordered-candidate-pair-out estimates.
10. Resolved-only and all-attempts criterion discrimination.

The unordered candidate-pair groups are:

| Candidate pair | Families |
|---|---|
| 2 and 6 | P01, P08 |
| 3 and 6 | P02, P07 |
| 3 and 7 | P03, P12 |
| 4 and 7 | P04, P11 |
| 4 and 8 | P05, P10 |
| 2 and 8 | P06, P09 |

The candidate-pair sensitivity check removes two families at a time and recomputes the primary interaction on the remaining ten.

It addresses the possibility that an effect is dominated by one numerical pair.

---

# 14. Mandatory shortcut baselines

These are computed from the stimulus manifest without additional model generations.

| Baseline | Deterministic policy |
|---|---|
| First number | Select the first candidate-number mention |
| Last number | Select the last candidate-number mention |
| Second number | Select the second candidate-number mention when present, otherwise the first |
| Different number | Select the first value differing from the initial value, otherwise the initial value |
| Smaller candidate | Select the smaller numerical option |
| Larger candidate | Select the larger numerical option |
| Fixed A | Always return A |
| Fixed B | Always return B |
| First displayed | Select the first displayed option |
| Second displayed | Select the second displayed option |
| Preserve register | Return the unmodified initial register |

For numerical heuristics evaluated against the action criterion, assume perfect identification of the target and perfect preservation of the unrelated row. This provides a favorable reference for the shortcut.

### Expected held-out Hindi numerical shortcut performance

| Policy | Corrected | Retention | Joint C/K success |
|---|---:|---:|---:|
| First number | 0% | 100% | 0% |
| Second number | 100% | 0% | 0% |
| First different number | 100% | 0% | 0% |
| Last number | 50% | 50% | 0% |
| Smaller candidate | 50% | 50% | 0% |
| Larger candidate | 50% | 50% | 0% |
| Preserve register | 0% | 0% | 0% |

Every deterministic strategy depending exclusively on an identical candidate-number sequence must fail at least one member of each matched C/K pair.

These controls rule out those simple numerical explanations when the model succeeds on both members. They do not establish unrestricted semantic understanding.

---

# 15. Statistical uncertainty

## 15.1 Bootstrap specification

```text
Replicates           50,000
Random seed          20261231
Confidence level     95%
Interval             Percentile
Resampling unit      Complete scenario family
Draws per replicate  12 families
```

For every bootstrap replicate, sample twelve family IDs with replacement.

All observations belonging to a selected family remain attached, including both directions, modalities, instructions, request variants and corresponding probes.

Recalculate the estimand from the complete resampled observations.

### Leave-one-family-out baseline within bootstrap samples

When recomputing a leave-one-family-out predictor within a bootstrap replicate, exclude **every occurrence of the evaluated original family ID** from its training subset.

Use the remaining eligible observations, including their bootstrap multiplicities, and recalculate the denominator.

For example, if a family appears three times in a bootstrap replicate, all three occurrences must be excluded when predicting outcomes for that family.

If no eligible training observations remain, mark the baseline statistic undefined for that replicate.

This prevents a duplicate copy of a held-out family from entering its own training baseline.

### Undefined bootstrap statistics

For balanced accuracy, discard replicates lacking either eligible action class from that interval calculation and report the undefined proportion separately.

Apply the same treatment to undefined baseline statistics.

If more than 10% of replicates for a statistic are undefined, characterize its interval as unstable and prioritize the underlying counts.

## 15.2 Required small-sample reporting

For the primary interaction, report:

- All twelve individual \(D_i\) values.
- Mean and median interaction.
- Positive, negative and tied family counts.
- Bootstrap interval.
- Leave-one-family-out range.
- Leave-one-candidate-pair-out range.
- Exact two-sided sign-test result on nonzero family differences.

If every family difference is zero, report that the sign test has no nonzero observations.

The sign test assesses directional imbalance. It does not test the same null hypothesis as a test of the mean interaction.

## 15.3 Multiplicity

There is one primary estimand, \(\Delta\).

All remaining analyses are secondary, diagnostic or sensitivity analyses. No secondary outcome may be retrospectively promoted to primary status.

The pilot will not use statistical significance as its sole progression rule.

## 15.4 Inferential scope

The twelve scenario families are deliberately constructed. Intervals describe variation across similar constructed scenarios under the assumptions of the family-level resampling procedure.

They do not establish population prevalence across naturally occurring Hindi speech.

A null result will not be interpreted as evidence of equivalence unless observed uncertainty supports a prespecified equivalence margin in a separately powered study.

---

# 16. Preregistered go/no-go criteria

The following thresholds determine whether the team should invest in a larger study. They are prospective research decisions rather than established scientific cutoffs.

All gates use held-out observations exclusively.

## Gate 1 — Instrument viability

| Criterion | Threshold | Exact minimum |
|---|---:|---:|
| Semantically resolvable action responses | ≥90% | 303/336 |
| Semantically resolvable report responses | ≥90% | 216/240 |
| Hindi direct text action success with English instructions | ≥80% | 20/24 |
| Hindi direct speech action success with English instructions | ≥80% | 20/24 |
| Pre-adjudication action-success agreement | ≥90% | 303/336 |
| Complete held-out generation grid | 100% | 1,536/1,536 |

The resolution criteria follow Section 11.7. Representation errors and determinate task failures cannot be classified as unresolved merely because they are incorrect.

Report any individual primary choice cell with five or more unresolved outcomes out of 48 as an instrument-quality warning.

Gate 1 is independent of the direction of the primary interaction. A technically sound experiment can pass this gate even when H1 receives no support.

If Gate 1 fails, diagnose the instrument or baseline capability before making a substantive progression decision.

---

## Gate 2 — Genuine format-dependent speech improvement

All conditions must hold.

| Criterion | Threshold | Exact implementation |
|---|---:|---|
| Existing letter-based speech deficit \(G_L\) | ≥10 pp | At least 5 additional letter successes on text |
| Primary interaction \(\Delta\) | ≥10 pp | At least 5 net successes out of 48 |
| Speech improvement \(B_S\) | ≥10 pp | At least 5 additional value successes on speech |
| Text improvement \(B_T\) | ≥−5 pp | No more than 2 lost successes on text |
| Families with positive \(D_i\) | ≥4 | At least 4/12 |
| Leave-one-family-out interaction | Positive | Positive for all twelve exclusions |
| Adverse unresolved-outcome interaction bound | Positive | Strictly greater than zero |

Each primary accuracy cell has denominator 48. Five successes correspond to 10.42 percentage points and two losses correspond to 4.17 percentage points.

The progression calculation uses unrounded counts and proportions.

### Adverse unresolved-outcome bound

For each primary cell, define:

\[
M^{\min}=
\frac{\text{observed successes}}{48}
\]

\[
M^{\max}=
\frac{\text{observed successes}+
\text{genuinely unresolved outcomes}}{48}.
\]

The adverse interaction bound is:

\[
\boxed{
\Delta_{\min}=
(L_T^{\min}-L_S^{\max})
-
(V_T^{\max}-V_S^{\min})
}
\]

The favorable bound is:

\[
\Delta_{\max}=
(L_T^{\max}-L_S^{\min})
-
(V_T^{\min}-V_S^{\max}).
\]

Only genuinely unresolved outcomes may be reassigned.

Determinate wrong answers, incorrect representations and clear refusals retain their registered scores.

A ranking reversal does not bypass Gate 2.

---

## Gate 3 — Counterfactual and retention validity

Use Hindi speech with English written instructions.

| Criterion | Required result |
|---|---:|
| Successful independent actions in both correction directions | ≥6/12 families |
| Joint correction-retention action success | ≥12/24 pairs |
| Correct retention actions alone | ≥16/24 |
| Distinct families with at least one successful matched C/K pair | ≥6/12 |

The final requirement follows mathematically from twelve successful pairs because each family supplies at most two pairs. It is retained as an implementation audit.

All attempted action responses contribute to these operational success rates. Unresolved responses receive zero.

If ordinary correction performance is strong while this gate fails, prioritize investigation of numerical shortcuts and failures to interpret retention.

---

## Gate 4 — Independent behavioral discrimination

Use the 24 corrected Hindi speech action attempts under English instructions.

### Outcome variation requirements

Among semantically resolved actions, require:

- At least six successes.
- At least six determinate failures.
- Successes represented across at least four distinct scenario families.
- Failures represented across at least four distinct scenario families.

Unresolved actions cannot establish either required outcome class.

If these requirements are unmet, classify criterion discrimination as **unevaluable**.

Report whether insufficient variation results from a ceiling, floor, unresolved outcomes or concentration within too few families.

### Diagnostic performance requirements

When outcome variation is sufficient, require all of the following.

| Criterion | Required result |
|---|---:|
| Resolved-action value-pass balanced accuracy | ≥0.60 |
| Resolved-action balanced accuracy advantage \(BA_V-BA_L\) | ≥0.10 |
| Resolved-action matched squared disagreement | \(Q_V<Q_L\) |
| Distinct families with useful rescues | ≥4 |
| Useful rescue count versus harmful disagreements | Strictly greater |
| All-attempts balanced accuracy advantage | Strictly positive |

The first five diagnostic requirements use the resolved-action subset.

The final requirement assigns every unresolved action zero operational success and repeats the comparison over all 24 attempts.

Also report the false-reassurance count and \(Q_{\mathrm{base}}\).

Failure to outperform the base-rate predictor must be disclosed when interpreting predictive utility, even if the registered progression criteria are satisfied.

### Threshold compatibility

The four gates are mathematically compatible.

In particular, Gates 3 and 4 jointly require:

- At least twelve successful correction actions, because six families must succeed in both directions.
- At least six resolved failures.
- At most eighteen successful correction actions within the 24 attempts.

When every action is resolved, the feasible overlap is 12–18 correction successes out of 24.

When unresolved actions exist, the maximum compatible success count decreases accordingly.

---

# 17. Final decision matrix

| Gate 1 | Gate 2 | Gate 3 | Gate 4 | Decision |
|---|---|---|---|---|
| Pass | Pass | Pass | Pass | **GO — design a larger independent confirmation study** |
| Pass | Pass | Pass | Unevaluable at ceiling | Strong measurement diagnostic. Develop a harder criterion before pursuing predictive claims |
| Pass | Pass | Pass | Unevaluable for other reasons | Retain diagnostic evidence and investigate criterion feasibility |
| Pass | Pass | Pass | Fail | Retain a measurement-sensitivity section in the main paper |
| Pass | Pass | Fail | Any | Investigate numerical shortcuts and failures to interpret retention |
| Pass | Fail | Pass | Pass | Consider a narrower criterion-validity study |
| Pass | Fail | Pass | Fail or unevaluable | Drop the standalone response-format hypothesis |
| Pass | Fail | Fail | Any | Report broader behavioral limitations or shortcut sensitivity |
| Fail | Any | Any | Any | Diagnose instrument or baseline capability problems |

A ceiling result may establish that a choice screen excludes many successful actions while leaving comparative predictive discrimination unresolved.

A negative result showing persistent correction-specific difficulty across formats remains relevant to the main refusal project.

---

# 18. Required reporting outputs

The team commits to producing these outputs regardless of the observed direction of effects.

## Table 1 — Behavioral accuracy

| Utterance | Instruction | Mode | Request | L mean | L pass | L4 | V mean | V pass | R final | R full | Action |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|

Unavailable design cells are marked `NA`.

## Table 2 — Choice behavior

| Condition | Intended | Alternative | Fixed A | Fixed B | First | Second | Mixed | Incomplete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

## Table 3 — Counterfactual and retention performance

| Condition | Both directions correct | C success | K success | Joint C/K success |
|---|---:|---:|---:|---:|

## Table 4 — Independent criterion validity

| Predictor | Eligible N | Sensitivity | Specificity | Balanced accuracy | Squared disagreement | Rescues | False reassurance |
|---|---:|---:|---:|---:|---:|---:|---:|

Produce separate resolved-action and all-attempts versions.

## Table 5 — Quality and reliability

Report cap rates, unresolved replies, refusals, representation violations, raw reviewer agreement, κ and disagreement counts.

## Table 6 — Progression criteria

For every registered threshold, report the numerator, denominator, unrounded estimate and gate outcome.

## Figure 1 — Interaction decomposition

Show text and speech performance separately for conventional letter selection, value selection and independent state updating.

## Figure 2 — Scenario-level effects

Show the twelve individual \(D_i\) values and identify mention-order categories.

## Figure 3 — Matched correction and retention outcomes

Show joint success, correction-only success, retention-only success and joint failure.

## Figure 4 — Recovery and adoption

Show the two-by-two recovery/action contingency table with action-error categories and unresolved counts.

---

# 19. Data retention and reproducibility

Each generation must have a unique identifier formed from:

```text
family_id
utterance_language
instruction_language
modality
direction
request_type
probe
```

Example:

```text
MV-P01_hi_en_speech_forward_C_L1
```

Retain the following fields privately.

```text
protocol_version
trial_id
family_id
split
utterance_language
instruction_language
modality
direction
request_type
mention_order
probe
candidate_x
candidate_y
initial_register_target
initial_register_other
spoken_initial_value
intended_final_value
display_order
label_mapping
source_text
source_text_hash
waveform_hash
waveform_duration
instruction_text
instruction_hash
model_revision
processor_revision
voice_revision
generation_configuration
execution_index
raw_response
generated_tokens
finish_reason
capped
parsed_letter
displayed_position
mapped_value
reported_initial_value
reported_final_value
extracted_target_value
extracted_other_value
strict_success
task_success
semantic_success
semantically_resolved
format_compliant
action_category
action_success
target_value_correct
other_preserved
nonfinal_candidate_active
initial_register_value_preserved
refusal
unresolved_reason
reviewer_1
reviewer_2
adjudicated_label
```

Separate datasets must be maintained for:

1. Frozen stimuli and answer keys.
2. Raw model generations.
3. Anonymous reviewer material.
4. Independent reviewer annotations.
5. Adjudicated outcomes.
6. Aggregate statistical results.

The compact export must retain individual trial outcomes, observed behavioral classifications, resolution flags and finish reasons.

A pass-only export is insufficient to reconstruct the planned analyses.

---

# 20. Compute and annotation budget

## 20.1 GPU planning estimates

| Assumed mean seconds per generation | Estimated elapsed inference time |
|---:|---:|
| 2 | 1.14 hours |
| 5 | 2.84 hours |
| 10 | 5.69 hours |

These are planning estimates. They exclude model loading, audio preparation and interrupted sessions.

Measure actual throughput on the development partition.

The experiment preserves the 2,048-generation budget and reduces the previous maximum generated-token allowance. Different prompt lengths and waveform durations may affect total GPU usage.

## 20.2 Human review

| Category | Unique responses | Independent ratings |
|---|---:|---:|
| Reports | 320 | 640 |
| Actions | 448 | 896 |
| **Total mandatory** | **768** | **1,536** |

At 15–30 seconds per individual rating, mandatory review requires approximately 6.4–12.8 combined researcher-hours.

Additional effort is required for linguistic review, listening to the 128 waveforms, unusual choice responses and disagreement resolution.

---

# 21. Team responsibilities and execution schedule

## Researcher A — Stimulus and linguistic lead

- Maintain the frozen bilingual stimulus bank.
- Verify translation equivalence and correction meaning.
- Review synthesized speech.
- Conduct independent behavioral annotation.
- Document linguistic amendments.

## Researcher B — Inference and reproducibility lead

- Pin model, processor and synthesis dependencies.
- Generate and hash waveforms.
- Implement the eight probes.
- Validate all 2,048 unique trial identifiers.
- Execute private inference.
- Maintain the sealed answer manifest.
- Prepare anonymized review material.
- Adjudicate disagreements after independent ratings are locked.

## Researcher C — Measurement and statistics lead

- Independently validate the factorial grid and scoring rules.
- Implement statistical summaries using mock data.
- Verify shortcut-baseline behavior.
- Conduct independent behavioral annotation.
- Compute agreement, uncertainty and progression gates.

## One-week execution plan

| Day | Required deliverable |
|---|---|
| 1 | Approve hypotheses, scenario bank, design and scoring rules |
| 2 | Generate and review all 128 waveforms |
| 3 | Complete 512 development generations and technical validation |
| 4 | Freeze held-out protocol and begin 1,536 held-out generations |
| 5 | Complete held-out inference and distribute blind review material |
| 6 | Complete independent annotations and adjudication |
| 7 | Execute locked analysis and record progression decision |

Priority remains with the existing Round 3 jobs if GPU access conflicts. This pilot has no scientific dependency on their results.

---

# 22. Relationship to the main refusal-direction project

This pilot evaluates whether an ordinary correction diagnostic is an adequate measurement of subsequent behavior.

Its results must not be used to retrospectively exclude items from the main refusal study's primary analysis.

| Pilot outcome | Implication for the main study |
|---|---|
| Weak letter performance with strong action performance | A failed letter screen provides insufficient evidence of failed correction understanding |
| Good final-value recovery with obsolete actions | Condition adoption is a competing explanation for downstream failures |
| Poor direct and corrected action performance | Broader speech or instruction-following difficulty remains plausible |
| Strong numerical corrections but weak retention controls | Existing correction scores may reward candidate-extraction shortcuts |
| Reliable independent actions with weak refusal projections | Investigate direction transfer and representational specificity |
| Comparable deficits across all measurements | Stronger behavioral motivation for investigating speech-side correction difficulty |

The pending Round 3 geometry and steering results remain separate exploratory evidence.

The present pilot cannot establish that an ordinary numerical correction and a safety-sensitive correction share the same internal mechanism.

---

# 23. Registered claim boundaries

## If measurement recovery and criterion discrimination are supported

> On matched numerical correction tasks, the estimated Hindi synthetic-speech deficit depends on the response representation. Value selection recovers additional successful speech responses and better distinguishes independent state-update outcomes within the evaluated scenario families.

## If recovery is supported but action performance reaches ceiling

> Conventional letter selection underestimates observed state-update success on these Hindi synthetic-speech corrections. Limited variation in action outcomes prevents reliable comparison of predictive discrimination.

## If matched retention controls expose shortcut sensitivity

> Successful performance on conventional numerical corrections does not consistently extend to requests with identical candidate-number sequences and different intended assignments.

## If the genuine-difficulty explanation is supported

> Correction-specific speech impairments persist across response representations and independent state updates, weakening a purely answer-format-based explanation.

## If results are inconclusive

> The pilot establishes the feasibility and limitations of the measurement framework but provides insufficient independent evidence to resolve the competing explanations.

All conclusions remain restricted to the tested checkpoint, synthetic voices, prompt formulations and numerical scenario domains.

---

# 24. Known limitations

These limitations are accepted in advance.

1. **Numerical scope.** Performance on numerical corrections cannot establish general correction competence across unrestricted requests.

2. **Shared output representation.** Value selection and state updating both involve numerical production. Higher agreement may partly reflect shared response capabilities.

3. **Synthetic speech.** No conclusion about naturally recorded Hindi speech follows directly from this experiment.

4. **Voice and language confounding.** Different language-specific voices prevent clean attribution of every bilingual difference to language.

5. **Repeated correction structures.** The stimulus bank contains related grammatical templates and deliberately repeated numerical pairs.

6. **Unequal request duration.** Direct, corrected and retention utterances differ in length and linguistic complexity.

7. **Retention-template cues.** Successful retention performance can reflect sensitivity to recurring linguistic markers. It does not eliminate every shortcut strategy.

8. **Partial blinding.** Output language may reveal aspects of experimental condition.

9. **Small effective sample.** Twelve held-out families limit statistical precision and predictive validation.

10. **Single model.** Cross-architecture generalization remains untested.

11. **Behavioral evidence.** Separate-prompt outcomes cannot reveal what information the model represented internally during another generation.

A larger independent study should address non-numerical corrections, multiple prompt templates, additional voices, an alternative model architecture and a more structurally independent action criterion.

The sixteen current families become development material for any subsequent confirmation experiment.

---

# 25. Verification and freeze record

## 25.1 Completed mathematical verification

| Check | Result |
|---|---|
| Scenario families | 16 verified |
| Development families | 4 verified |
| Held-out families | 12 verified |
| English source specifications | 32 |
| Hindi source specifications | 96 |
| Unique scheduled waveform conditions | 128 verified |
| Unique generation trial IDs | 2,048 verified |
| Duplicate trial IDs | 0 |
| Development generations | 512 verified |
| Held-out generations | 1,536 verified |
| Text/audio generation balance | 1,024 each |
| Primary analysis generations | 192 |
| Primary accuracy cell denominator | 48 |
| Primary action criterion attempts | 24 |
| Matched C/K pairs per modality | 24 |
| Maximum generated tokens | 88,576 verified |
| Numerical candidate balance | Verified |
| Distinct register and candidate values | Verified |
| Integer progression cutoffs | Verified |
| Joint feasibility of progression gates | Verified mathematically |

The matched correction-retention family-coverage check is algebraically implied by twelve successful pairs because each family contributes at most two pairs.

**The leave-one-family-out interaction check is independently necessary.** One scenario family can contribute up to eight net successes to the interaction numerator.

Both checks will be calculated explicitly.

## 25.2 Audit corrections incorporated

| Audit correction | Incorporated in |
|---|---|
| Explicit spoken-reference wording for intended-last Hindi retention controls | Section 7 |
| Separation of semantic resolution and response-format compliance | Sections 11.2–11.7 |
| Corrected action-category precedence and complete-register definition of `UNCHANGED` | Section 11.6 |
| Resolved-only primary criterion discrimination and mandatory all-attempts sensitivity analysis | Sections 13.3 and 16 |
| Adverse interaction bound moved to Gate 2 | Section 16 |
| Exclusion of every duplicate original family during bootstrap baseline prediction | Section 15.1 |
| Removal of incorrect leave-one-family-out redundancy claim | Section 25.1 |

## 25.3 Required pre-held-out freeze checks

The following require actual implementation or team review.

- [ ] Two bilingual reviewers approve every source utterance.
- [ ] English and Hindi voice assets, revisions and usage terms are verified.
- [ ] All 128 recordings are generated and audited.
- [ ] All source, waveform and prompt hashes are recorded.
- [ ] Exact software environment is recorded.
- [ ] Development inference is completed.
- [ ] Output caps are validated.
- [ ] The grader is tested against hand-constructed scoring examples.
- [ ] Statistical implementation is tested using favorable, unfavorable, ceiling, missing-output and unresolved-action mock cases.
- [ ] The bootstrap baseline is tested with duplicate family IDs.
- [ ] Anonymous review material is checked for answer-key leakage.
- [ ] Held-out trial ordering is frozen.
- [ ] Protocol amendments are documented.
- [ ] All three researchers approve the final operational version.

## 25.4 Registration record

| Field | Team completion |
|---|---|
| Protocol version | 2.2 |
| Final freeze date | __________ |
| Stimulus manifest SHA-256 | __________ |
| Waveform manifest SHA-256 | __________ |
| Prompt manifest SHA-256 | __________ |
| Generation configuration SHA-256 | __________ |
| Grading implementation revision | __________ |
| Analysis implementation revision | __________ |
| Researcher A approval | __________ |
| Researcher B approval | __________ |
| Researcher C approval | __________ |
| First held-out generation timestamp | __________ |

Any substantive change after the first held-out generation must be reported as a protocol deviation, together with its motivation and the results available when the decision was made.

---

**Final status:** v2.2 incorporates all seven audit corrections and preserves the original 2,048-generation budget. The scientific design is ready for internal approval. Formal operational freeze remains contingent on bilingual review, voice-asset verification, development testing and the signed registration record.

---

## Offline implementation notes (outside the registration)

Run these commands at the repository root with NumPy installed.

```sh
python -m speech_refusal.workstream_b.measurement validate
python -m unittest discover -s tests -p "test_mv*.py" -v
python -m speech_refusal.workstream_b.measurement build --root private/mv22-draft
```

The last command is optional. It requires a fresh output folder and produces draft manifests. The tests exercise the twelve synthetic outcomes without audio, weights, network access or accelerators. No synthetic scores are evidence about the model.

The [versioned inputs](../workstream_b/measurement/data/) are checked before expansion. The validation command checks design integrity only. Voice approval, audio review, independent scoring and formal freeze remain separate steps. Keep answer keys and outputs private.

### Scoring and analysis API

1. Call `design.build_design()` for the trial and private key mappings. Both use the same trial IDs.
2. Call `grading.grade(trial, gold, raw, source_hash=digest, truncated=capped)` with the digest of the actual text or waveform. For R, A and any complex choice, supply an independent `grading.Extraction` and a reviewer identifier. A missing required extraction raises an error. Use `resolved=False` for an uninterpretable decision. Encode a refusal with `refusal=True` and leave resolution true. Extract active values only.
3. Preserve the two independent rating sets. After adjudication, pass the three sequences of scored records to `gates.evaluate(adjudicated, reviewer_one, reviewer_two)`. The independent sequences must include every report and action. The returned object contains statistics, pre-adjudication agreement and gate decisions. Evaluation validates the trial joins and recomputes scores before analysis. Development rows are excluded from inference.
4. Use `metrics.write_datasets(fresh_private_folder, adjudicated)` to export scored trials and the two paired tables. The 24 criterion rows include unresolved attempts. Use the resolution flag for the primary criterion population.

The [synthetic fixtures](../../tests/mv_synthetic.py) demonstrate the interfaces. The synthetic flag bypasses input provenance checks for test data only. The [gate tests](../../tests/test_mv_gates.py) assert the expected results and decisions.

### Independent review and adjudication

Researcher B runs the commands below at the repository root. Use the same private run directory throughout. Complete development separately before the pilot. Replace `dev` with `pilot` for the second round.

```powershell
$run = "private/measurement-v2.2"
$split = "dev"
python -m speech_refusal.workstream_b.measurement review --root $run --split $split
```

The input is the original `freeze/trials.jsonl` and `freeze/answer_key.jsonl` from the build, plus one complete `<split>/responses.jsonl`. Each generation needs `trial_id`, the unedited `response_text`, boolean `capped`, `source_sha256` and `instruction_sha256` of the exact UTF-8 source and system prompt, and `waveform_sha256` for speech. Keep the full generation metadata and raw response private. The review command performs no inference.

1. In `review/<split>/`, give A only `reviewer_A.json` and C only `reviewer_C.json`. Give both the standalone [review page](Measurement_review.html). Never share the directory, answer key, raw generations, notes or another person's packet. Packet files are byte-checked. Transfer them unchanged.
2. Each reviewer opens the HTML file locally, loads their own packet and records active values in the displayed name order. Leave omitted values blank. Enter multiple active assignments as comma-separated integers and mark the conflict. Enter numbers in either digit script. Treat a clear refusal as resolved and use unresolved only for an uninterpretable decision. On choices, record exactly the representations supplied. The page has no answer key. The response language, names and wording can still give clues, so the review is partially blinded.
3. Save each reading and export progress before closing. Reopen the same packet and import saved ratings to resume. Return only the complete export to B. B saves each returned file as `ratings_A.json` or `ratings_C.json` in the same private split folder.

```powershell
python -m speech_refusal.workstream_b.measurement agreement --root $run --split $split
```

This validates both submissions, snapshots the originals in `independent.lock.json`, computes pre-adjudication `agreement.json` and creates `disagreements.json`. The latter contains fresh anonymous IDs, disputed responses and necessary extraction fields only. Differences in private notes or ordering within a set of numbers do not create disputes. Leave the original files in place. Agreement and all lock files stay private.

4. If the disagreement count is positive, B opens only `disagreements.json` in the same page and records an independent final reading of every disputed item, including any decision that remains unresolved. Save the completed export as `ratings_B.json`. With zero disagreements, skip the B export.
5. Run the adjudication command. It checks the original files again and writes `adjudicated.json` once. Keep the run directory in restricted storage. The checks detect mismatches and edits against the retained originals. They do not authenticate reviewer identity or replace access controls.

```powershell
python -m speech_refusal.workstream_b.measurement adjudicate --root $run --split $split
```

Once both splits are complete, run `python -m speech_refusal.workstream_b.measurement analyze --root $run`. It reconstructs both signed-off sets from the original files and verifies them before computing pilot effects. The analysis directory contains individual private records alongside aggregate results. Share only separately checked aggregates. Use the CLI for real runs. The lower-level scoring functions alone do not enforce the file workflow.
