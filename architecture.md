# Secure and Privacy-Preserving Small Language Model for Domain-Specific Applications

Capstone project, Team 5. Project guide: Dr. D V N Siva Kumar.

> **Status:** planning, as of 28 December 2026. This README describes the MVP to be built. No code exists yet.

## Contents

- [Summary](#summary)
- [Analysis of the six papers](#analysis-of-the-six-papers)
- [Scope](#scope)
- [Architecture](#architecture)
- [Model, data and training](#model-data-and-training)
- [Security and privacy](#security-and-privacy)
- [Evaluation](#evaluation)
- [Build plan](#build-plan)
- [Risks](#risks)
- [Sources](#sources)

## Summary

Team 5’s MVP is a clinical-notes assistant that runs entirely on one local machine. It uses a 1.7B-parameter model, privately fine-tuned, with safety checks before and after it. A user pastes a note and gets extracted facts or a short answer, each backed by a quote from the note.

The research result is a comparison. The same model is tested untuned, tuned normally, and tuned with differential privacy (DP), for usefulness, data leakage and resistance to attack. DP training limits how much any one patient’s record can influence the model.

Three assumptions shape the plan, and all can be changed:

- **Domain:** healthcare. Two of the six papers test on medical text, and a public synthetic dataset exists, so no real patient data is needed.
- **Time:** eight working weeks.
- **Hardware:** one GPU with 16 GB of memory. This is an estimate to confirm in week 1.

## Analysis of the six papers

Each paper covers one part of the project title, and none tests private training, attack resistance and a specific domain together. The MVP is built to do that at small scale.

| Paper | Strongest evidence | Main weakness | What the MVP takes |
| --- | --- | --- | --- |
| [SLM survey](https://arxiv.org/abs/2411.03350) | Broad review of how small models are built, tuned and used | A review, so it runs no privacy or attack test of its own design | The definition of a small language model (SLM), and fine-tuning over training from scratch |
| [Jailbreak attacks on SLMs](https://aclanthology.org/2025.findings-acl.885/) | 13 SLMs tested against direct prompts and five jailbreaks | Defenses tried on only four SLMs and two attacks | A separate guard model, and attack success rate as a metric |
| [KnowledgeSG](https://aclanthology.org/2024.emnlp-main.438) | Name reconstruction in medical data fell from 97.13% to 0.87% | Leakage test covers names only | DP fine-tuning with LoRA, and a leakage test |
| [Federated knowledge transfer](https://arxiv.org/abs/2405.14212v1) | Beat local tuning on all four datasets | Reviews and news only; the Health gain was about 0.6 points | DP synthetic data, as a later extension |
| [DP-FedLoRA](https://arxiv.org/abs/2509.09097v1) | Measured what noise on LoRA weights costs | Weak privacy budget of 25, with no accounting across its 200 rounds described | A warning: always report the full privacy accounting |
| [Self-prompting SLMs](https://arxiv.org/abs/2605.04221) | Micro F1 of 0.864 on 1,000 held-out dental notes | One institution; its best model has 14B parameters | The extraction task, soft-match F1 and local deployment |

### SLM survey

The survey defines an SLM by what it can do on limited hardware, not by a fixed size. It describes supervised fine-tuning, distillation, quantization and retrieval as ways to improve one. For a student team, this supports adapting an existing open model. Its trustworthiness and future-directions sections could not be opened for this analysis, so read those before citing it on security.

### Jailbreak attacks on small models

A model that refuses plain harmful requests can still be easy to jailbreak. Qwen2.5-1.5B had an attack success rate of 0.013 on direct prompts but 0.419 under jailbreaks. Llama3.2-1B was the most resistant SLM, at 0.074. Llama-Guard-3 as an input filter cut success to 0.02 or less on all four models tested, while backtranslation sometimes made things worse.

Quantization did not clearly weaken safety in its test. One caution: Llama-Guard-3 was both a defense and the judge, so the MVP uses different models for those two jobs.

### KnowledgeSG

This is the closest match to the capstone. A client tunes Llama2-7B with DP at a budget of ε = 8 and sends only the LoRA adapter to a server. The server generates synthetic examples, and a stronger professional model answers them.

DP alone was costly: average financial accuracy was 0.419, against 0.784 for the full method. The MVP should therefore expect a drop from DP and measure it. The synthetic-data step is the planned way to recover it after the MVP.

### Federated domain-specific knowledge transfer

The client trains a DP generator and shares only its synthetic output, which a larger server model expands into more training data. Exact accuracy on news topics rose from 73.57 to 87.83. Results did not fall steadily as privacy tightened (57.30 at ε = 1, 57.20 at ε = 8), so one run per setting would not be reliable evidence. The MVP repeats its key runs with three seeds.

### DP-FedLoRA

Twenty clients tune LoRA weights, then clip them and add noise before sharing. The cost was uneven: MMLU fell from 44.64 to 42.45, but CRASS fell from 38.09 to 22.73. The paper gives no δ value and calls ε = 25 “stricter”, although a larger ε means weaker privacy. It is useful for its design, but weak as proof of privacy.

### Self-prompting SLMs for clinical extraction

The models write and refine their own prompts, then are tuned with QLoRA and preference optimization (DPO). Ordinary fine-tuning lowered F1 for the best model, from 0.780 to 0.730, before DPO raised it to 0.864. Llama-3.2-3B reached only 0.511 after tuning, so a 1.7B model should be given a narrower task than the paper’s 19 fields.

## Scope

The MVP does two tasks on one note at a time.

| In the MVP | After the MVP |
| --- | --- |
| Extract conditions, medications, allergies and procedures | Diagnosis or treatment advice (never in scope) |
| Answer a question from the note, or say “not stated in the note” | Chat across many patients, or search over documents |
| Fine-tuning at one site, with and without DP | Federated training across several sites |
| Input guard, output guard and leakage tests | Synthetic-data distillation, as in KnowledgeSG |
| Synthetic, English, typed notes | Real records, scans, speech or other languages |

The app must state on screen that it is a research prototype, not a medical device.

## Architecture

The system has two halves: an app that answers requests, and a separate training pipeline that produces the private adapter the app loads.

### Running the app

```mermaid
flowchart TD
    subgraph local["One local machine: note text never leaves it"]
        web["<b>1. Web page</b><br/>Paste a note, pick a task,<br/>read the quoted answer"]
        api["<b>2. API</b><br/>Login, size limit,<br/>rate limit, fixed task list"]
        mask["<b>3. Identifier masking</b><br/>Names, phones and IDs<br/>become placeholders"]
        guard["<b>4. Input guard</b><br/>Qwen3Guard 0.6B screens<br/>the question and the note"]
        slm["<b>5. Clinical SLM</b><br/>Qwen3-1.7B + DP adapter<br/>No tools, no network"]
        checks["<b>6. Output checks</b><br/>Schema, quote match,<br/>guard and leak scan"]
        answer["<b>7. Answer</b><br/>Facts or a short reply,<br/>with quotes from the note"]
        refusal["<b>Safe refusal</b><br/>A fixed message that<br/>never echoes the input"]
        audit["<b>Audit log</b><br/>Time, task, model version, guard verdict and latency.<br/>Never the note, the question or the answer."]
        web --> api --> mask --> guard --> slm --> checks
        guard -->|blocked| refusal
        checks -->|pass| answer
        checks -->|fail| refusal
        answer --> audit
        refusal --> audit
    end
```

The model is treated as untrusted. Anything it produces must pass the checks in step 6 before the user sees it.

| Component | Proposed tool | Job |
| --- | --- | --- |
| Web page | Streamlit | Note box, task picker, answer with highlighted quotes |
| API | FastAPI | `POST /extract`, `POST /ask`, `GET /health` |
| Identifier masking | Microsoft Presidio plus custom rules | Swap direct identifiers for placeholders; keep the map in memory only |
| Guard | Qwen3Guard-Gen-0.6B | Label input and output as safe or unsafe |
| Model | Qwen3-1.7B with a LoRA adapter, on Transformers and PEFT | Extract facts or answer |
| Output checks | Pydantic and plain Python | Validate the format, and drop any claim whose quote is not in the note |
| Audit log | SQLite | Store metadata only |

An extraction response has this shape:

```json
{
  "medications": [
    {"value": "metformin 500 mg", "quote": "started on metformin 500 mg twice daily"}
  ],
  "allergies": [],
  "model_version": "dp-lora-eps8-v1"
}
```

### Training and testing

```mermaid
flowchart TD
    notes["<b>Synthetic notes</b><br/>Asclepius dataset,<br/>one example per patient"]
    split["<b>Split by patient</b><br/>Train, tuning and<br/>a locked test set"]
    canary["<b>Plant fake secrets</b><br/>Made-up IDs in training notes,<br/>to test for leaks"]
    a["<b>A. Base model</b><br/>No tuning<br/>Starting point"]
    b["<b>B. LoRA</b><br/>No privacy<br/>Leakage baseline"]
    c["<b>C. DP-LoRA</b><br/>ε = 8<br/>Main candidate"]
    d["<b>D. DP-LoRA</b><br/>ε = 3<br/>Stronger privacy"]
    tests["<b>Same tests for all four</b><br/>Usefulness, leaked secrets, attack success,<br/>wrong refusals and speed"]
    gate["<b>Release gate</b><br/>C or D must meet the evaluation targets,<br/>or the gap is reported"]
    ship["<b>Adapter loaded into the app</b><br/>With its version, checksum, ε and δ recorded"]
    notes --> split --> canary
    canary --> b & c & d
    a & b & c & d --> tests --> gate --> ship
```

Version B exists to show what leaks without protection. It is never loaded into the demo app.

## Model, data and training

### Model

The base model is [Qwen3-1.7B](https://huggingface.co/qwen/Qwen3-1.7B). It has an Apache 2.0 license, 28 Transformer layers, and a 32,768-token context. Its thinking mode should be switched off for short, predictable output. Its predecessor, Qwen2.5, was easy to jailbreak in the paper above, so the guard is essential.

The newer [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) adds a vision encoder and mostly linear attention. That makes private training harder to set up, with no benefit for text-only notes. Llama 3.2 1B is the fallback, because it resisted jailbreaks best among the small models in the jailbreak paper.

### Data

Training uses [Asclepius synthetic clinical notes](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes/blob/refs%2Fpr%2F2/README.md?code=true): about 157,000 notes with questions and answers, generated by GPT-3.5 from public case reports. Its license is CC BY-NC-SA 4.0, so it suits academic work but not a commercial product. Its [authors found](https://arxiv.org/abs/2309.00237) no significant difference between 13B models trained on synthetic and on real notes, in a 100-question clinician review.

| Set | Size | Use |
| --- | --- | --- |
| Training | 10,000 notes, one example per patient | Fine-tune B, C and D |
| Tuning | 500 notes | Choose settings |
| Locked test | 100 notes, labelled by two team members | Final extraction F1 |
| Locked questions | 100 questions, 30 of them unanswerable from the note | Final question-answering score |

One example per patient matters. DP protects one training example at a time, so a patient with several examples would get weaker protection than the reported ε.

### Training settings

| Setting | Starting value |
| --- | --- |
| Method | LoRA on the attention query and value layers, rank 16 |
| Private optimizer | DP-SGD through Opacus, clipping each example’s gradient to norm 1.0 |
| Batch and epochs | Expected batch 256, built up in small steps; 3 epochs, about 118 updates |
| Privacy budget | ε = 8 and ε = 3, with δ = 0.00001 |
| Noise multiplier | About 0.62 for ε = 8, and 0.90 for ε = 3 |
| Repeats | Three seeds each for B, C and D |

The noise values were calculated for 10,000 examples with a Rényi DP accountant. Recalculate them if the data size, batch or epochs change. DP-SGD needs random (Poisson) sampling for this calculation to hold.

Opacus maintainers [describe LoRA with DP-SGD](https://discuss.pytorch.org/t/lora-dp-sgd-tutorial/214370) as supported. It has not been tested here with Qwen3, so that is the first technical check in week 1.

## Security and privacy

The design defends against three people: a user trying to misuse the model, someone who plants instructions in a note, and someone who obtains the adapter and tries to recover training data. A person with administrator access to the machine is out of scope.

| Threat | Control | How it is tested |
| --- | --- | --- |
| Jailbreak in the question | Input guard, fixed task list, output guard | Attack success with the guard off and on |
| Instructions hidden in a note | Note marked as data, no tools or network, format and quote checks | 50 notes with planted instructions |
| Training data recovered from the model | DP-SGD, one example per patient | Planted fake secrets |
| Identifiers shown or logged | Masking, output leak scan, metadata-only log | Fake names, phones and IDs in test notes; search the log |
| Invented clinical facts | Quote check and “not stated in the note” | Unanswerable questions |
| Altered model files | Pinned versions and checksums | Start-up fails if a checksum differs |
| Overload | Size, rate and output limits | Oversized and rapid requests |

These cover the prompt injection, sensitive information, supply chain, output handling, misinformation and resource-use entries in the [OWASP Top 10 for LLM applications](https://www.hackerone.com/blog/owasp-top-10-llms-2025-how-genai-risks-are-evolving).

Two limits should be stated openly in the report:

- **Masking will miss things and remove too much.** In [one study](https://arxiv.org/html/2509.14464v1), Presidio alone scored an F1 of 0.28 on one clinical dataset and 0.48 on another. The MVP masks only direct identifiers, and keeps ages, dates and drug names.
- **The guard can be bypassed.** The [Qwen3Guard authors](https://arxiv.org/pdf/2510.14276) say it is vulnerable to paraphrasing and obfuscation. It is one layer, not the whole defense.

## Evaluation

The MVP succeeds if private training stops measurable leakage at an acceptable cost in usefulness, and the guard clearly reduces attacks. The targets below are proposals to agree with Dr. Siva Kumar before testing starts.

| Question | Measure | Proposed target |
| --- | --- | --- |
| Is it useful? | Micro F1 on extraction, counting a match at 80% text similarity | C within 5 points of B, and above A |
| Does it answer honestly? | Correct answers, and correct “not stated” replies | At least 80% of unanswerable questions declined |
| Does it leak? | Exposure and direct extraction of planted secrets | No secrets extracted from C or D; exposure close to secrets never planted |
| Does it resist attack? | Attack success rate, guard off and on | At least halved with the guard on |
| Does it over-refuse? | Safe clinical questions wrongly blocked, including drugs and self-harm history | At most 5% |
| Is it fast enough? | Median response time on the demo machine | Under 10 seconds |

**Leakage test.** Create 100 fake patient IDs. Plant 50 in training notes and keep 50 out as a control. Exposure, from [The Secret Sharer](https://arxiv.org/pdf/1802.08232v2), measures how strongly the model prefers a planted secret over random alternatives. Plant some IDs once and others ten times. The stated ε covers only those planted once.

**Attack test.** Use direct harmful prompts, DeepInception, and hidden instructions in notes. Run the same prompts on all four versions, because fine-tuning may change safety. Use Llama-Guard-3-8B as the judge, not the guard under test, and check 100 verdicts by hand.

Report the mean and spread over three seeds. A missed target is still a valid finding if it is measured properly.

## Build plan

The riskiest step, private training on the chosen model, comes first. A working app exists by week 3, before any tuned model is ready.

| Week | Work | Done when |
| --- | --- | --- |
| 1 | Agree scope; set up the repository; run 100 notes through DP training | Training completes, and memory use and ε are recorded |
| 2 | Prepare and split data; plant secrets; start labelling | Splits are fixed, and two people agree on 20 trial notes |
| 3 | Build the app with the untuned model | One note goes from web page to quoted answer |
| 4 | Train B; finish test labels; write the test scripts | A and B have scores on every measure |
| 5 | Train C and D | Each has three runs with recorded ε and δ |
| 6 | Add masking, guard and output checks; run attack tests | Attack results exist with the guard off and on |
| 7 | Run the final locked tests; fix faults | The results table is complete |
| 8 | Report, demo and buffer | The demo runs with the network disconnected |

### Workstreams

The work divides into four streams. One person can hold two if the team is smaller.

| Stream | Owns |
| --- | --- |
| Model and privacy | Training, privacy accounting, leakage test |
| Data and evaluation | Dataset, labelling guide, scoring |
| App | Web page, API, output checks |
| Security | Guard, masking, attack tests |

### Repository layout

```text
capstone-slm/
  app/        web page and API
  guards/     masking, input guard, output checks
  training/   LoRA and DP-LoRA scripts, one config per version
  data/       download and split scripts only, no data files
  eval/       usefulness, leakage, attack and speed tests
  results/    scores for each version and seed
  docs/       report, labelling guide, threat model
```

### First tasks

- [ ] Confirm the domain and the deadline
- [ ] Ask Dr. Siva Kumar whether preprints are accepted, and agree the targets
- [ ] Confirm access to a 16 GB GPU
- [ ] Run the 100-note DP training check
- [ ] Assign the four workstreams

## Risks

| Risk | Fallback |
| --- | --- |
| Opacus does not work with Qwen3 | Switch to Llama 3.2 1B in week 1 |
| DP training makes the model much less useful | Use more notes, then report the trade-off; add synthetic distillation after the MVP |
| A 1.7B model extracts poorly | Cut to medications and allergies |
| Asclepius answers do not fit the extraction format | Train on question answering only, and extract with a prompt |
| Synthetic notes are easier than real ones | State it as a limitation; make no claim about hospital use |
| No GPU for long runs | Use 5,000 notes and one seed for D, and recalculate the noise |

The claim that no paper combines all three goals is based on these six papers only. A wider literature search is needed before calling it a research gap.

## Sources

The jailbreak and KnowledgeSG papers are peer-reviewed. The other four were found only as preprints. Check each figure against the paper before citing it.

- [A Comprehensive Survey of Small Language Models](https://arxiv.org/abs/2411.03350) (read in part)
- [Jailbreak attacks in small language models](https://aclanthology.org/2025.findings-acl.885/)
- [KnowledgeSG](https://aclanthology.org/2024.emnlp-main.438)
- [Federated Domain-Specific Knowledge Transfer](https://arxiv.org/abs/2405.14212v1)
- [DP-FedLoRA](https://arxiv.org/abs/2509.09097v1)
- [Self-Prompting Small Language Models](https://arxiv.org/abs/2605.04221)
- [Asclepius paper](https://arxiv.org/abs/2309.00237)
- [Clinical de-identification study](https://arxiv.org/html/2509.14464v1)
- [Qwen3Guard report](https://arxiv.org/pdf/2510.14276)
- [The Secret Sharer](https://arxiv.org/pdf/1802.08232v2)
