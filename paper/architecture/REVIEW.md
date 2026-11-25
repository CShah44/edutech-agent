# Review: *Multi-Agent Orchestration for Simplified Explanations: A Comparative Study of Architectures*

Target venue: **PAKDD 2027** (Wellington, 29 Jun – 2 Jul 2027). Deadline **4 Dec 2026 (AoE)** — 9 days from today.
Build checked: `pdflatex` → `bibtex` → `pdflatex` ×2, clean, **12 pages** (letter, 612×792 pt).

---

## Verdict

The engineering is sound and the reporting is unusually candid, but in its current form the paper
would most likely be rejected — not for lack of work, but because **its headline claim is
confounded by output length, and the paper's own archived data proves it**. There is a strong,
publishable paper hiding in this material, but it is a different paper from the one on the page:
not "staged orchestration improves explanation quality," but **"staged orchestration buys
reference-style brevity at a large cost in grounding and tokens."** That framing fits the PAKDD
special track almost exactly.

Two hard compliance issues (AI-use policy, page budget) must be fixed regardless of framing.

---

## A. Venue compliance — fix before anything else

### A1. Generative-AI policy conflict (highest risk: desk rejection)

The PAKDD 2027 Author's Kit states that generative AI tools

> "do not qualify as authors and **may only be employed for grammatical error correction**,"

and that any use "must be explicitly disclosed and explained in the submission form."

Your paper currently ends with:

> *AI assistance.* Generative AI assisted the manuscript drafting, analysis, and illustrations.

That is an accurate disclosure of a use the venue does not permit. As written, it is a
self-reported policy violation and a plausible desk-reject trigger. This is your decision, not
mine, but you must resolve it deliberately before submitting. The only defensible options are:

1. Determine the actual extent of AI involvement. If it was confined to language editing, narrow
   the statement to that and disclose it in the CMT form as required.
2. If substantial drafting/analysis was AI-generated, this venue's policy makes the submission
   ineligible as-is; either rewrite to your own authorship or target a venue whose policy allows it.

Do not simply delete the paragraph — non-disclosure is worse than disclosure, and CMT asks
directly. Also note the paper's authorship section should not claim AI "analysis," since the
quantitative results are the paper's substance.

### A2. Page budget: 12 pages including references, and you have zero slack

The limit is 12 pages *including* references and appendices. You are at exactly 12, with roughly
**1.3 pages of avoidable whitespace** caused by float placement (large gaps at the foot of
pp. 1, 2, 3, 7, and 10). That is not cosmetic — it is the budget you need for the revisions below.

Also: `llncs.cls` v2.25 does not set a paper size, so it inherits `article`'s default, which on
this machine is US Letter. LNCS is set for 15.5 × 23.5 cm. Pin the size explicitly
(`\documentclass[runningheads,a4paper]{llncs}`) so the build is reproducible across machines and
your page count is the one Springer will see.

### A3. Track choice

Submit to the **Special Track on Large Language Models and Agentic AI**, not the Research Track.
Its scope explicitly includes "multi-agent collaboration, specialization and orchestration for
data science and knowledge discovery," "cost, latency and sustainability of LLM and agentic
workflows," and "benchmarks and evaluation methodologies for LLMs and agents." All three fit.

The Research Track is a knowledge-discovery venue; as written, the paper has no data-mining
contribution and would read as an NLP education study in the wrong room. Even in the special
track, you should sharpen the KDD angle: retrieval as evidence selection, orchestration depth as
a design variable, and a cost–quality Pareto analysis.

### A4. Abstract length

182 words by my count (limit 200). Compliant but tight; it also tries to carry four separate
results. Rewrite it around one claim (see §G).

### A5. Double-blind

Clean — no author names, no self-citations, no identifying URLs. Good.

---

## B. The core scientific problem

### B1. The main result is a length artifact, and your own artifacts show it

The paper's headline is: five agents produce shorter answers (334.1 → 108.3 words) **and** higher
ROUGE-1 (0.167 → 0.235) and BERTScore F1 (0.455 → 0.522) at every checkpoint. The Discussion then
treats these as two findings: "fitting a short format and covering reference content are distinct
goals."

They are not independent. ELI5 reference answers are short (~130 words); your baseline answers
average 334 words. ROUGE and BERTScore F1 both penalize verbosity when the reference is short —
ROUGE through precision, BERTScore through the precision term of the F1. Shortening the hypothesis
toward the reference length raises both metrics mechanically.

I checked this against `non_llm_metrics_output/` and `output_length_analysis.csv` in this repo.

**BERTScore precision vs. recall (30,000 items per configuration, macro means):**

| | Baseline | Five agents | Δ |
|---|---|---|---|
| BERTScore **P** | 0.416 | 0.510 | **+0.094** |
| BERTScore **R** | 0.509 | 0.538 | **+0.029** |

The precision gain is **3.2× the recall gain**. Recall measures coverage of reference content — the
thing the paper claims to improve. It barely moves. The F1 gain is dominated by the model saying
less, not by it covering more.

**Length reduction vs. metric gain, per checkpoint (same 500-item sample):**

| Checkpoint | Words | ΔROUGE-1 | ΔBERT P | ΔBERT R |
|---|---|---|---|---|
| Gemma 7B-IT | 144.7 → 100.3 (−30.6%) | +0.014 | +0.054 | +0.017 |
| Gemma 2 2B-IT | 275.2 → 105.0 (−61.8%) | +0.058 | +0.071 | +0.015 |
| Llama 3.2 3B | 405.9 → 150.9 (−62.8%) | +0.082 | +0.081 | +0.025 |
| Mistral 7B | 310.2 → 109.8 (−64.6%) | +0.060 | +0.074 | +0.017 |
| Llama 3.2 1B | 329.3 → 92.6 (−71.9%) | +0.070 | +0.096 | +0.016 |
| Qwen2.5 3B | 389.0 → 98.9 (−74.6%) | +0.085 | +0.111 | +0.034 |
| Qwen2.5 7B | 484.3 → 100.4 (−79.3%) | +0.105 | +0.171 | +0.076 |

**Spearman ρ(Δwords, ΔROUGE-1) = 1.000 (n = 7); Pearson r = 0.987.** The ranking of checkpoints
by ROUGE gain is *exactly* the ranking by length reduction. Gemma 7B-IT, which barely shortened
(−31%), gained almost nothing (+0.014). Qwen2.5 7B, which shortened most (−79%), gained most
(+0.105). Multi-agent output length also collapses to a narrow band (92.6–150.9 words, SD ≈ 20)
from a baseline range of 144.7–484.3 (SD ≈ 118) — the 400–600-character instruction is
overwhelming the checkpoint differences.

A reviewer who computes this — and a PAKDD reviewer plausibly will — will conclude that §5.2
reports the length instruction, not the workflow.

**What to do.** Do not bury this. Report BERTScore P and R alongside F1, add the ρ = 1.00
correlation as a figure, and state the interpretation explicitly. Then run the decisive control:

> **Length-matched baseline.** Add the identical "400–600 characters" instruction to
> `vllm/baseline_vllm.py`, run 2–3 checkpoints on 500–1,000 questions, and recompute ROUGE and
> BERTScore. If the gap disappears, that is your paper. If it survives, the paper is
> dramatically stronger.

This is one day of vLLM compute and it is the single highest-value experiment available to you.
Without it, the central claim is unsupported.

### B2. Three variables change at once and the paper only acknowledges it

The multi-agent system differs from the baseline in retrieval, staging, and brevity instruction.
§7 says the scores "characterize the joint effect of these choices as implemented." That is honest
but not sufficient for a 12-page paper — it amounts to declining to identify the effect.

The fixed-evidence pilot is presented as the answer, but it changes the checkpoint (Llama 3.2 3B),
the runtime (Ollama vs. vLLM), the prompts (plain-text vs. structured), and the evidence source
(ALCE passages). It is a separate study, not an ablation.

You need at least a small factorial on 1–2 checkpoints: `{single-pass, single-pass + retrieval,
multi-stage, multi-stage + retrieval} × {brevity on, off}`. Eight conditions × 500 questions is
cheap. Even a 2×2 (retrieval × staging, brevity fixed) would let you say something causal.

### B3. The pilot's negative result is confounded with truncation

§6 reports that the five-role adaptation reached the 192-token per-call cap on **113 of 160
calls** — including **32 of 32** breakdown calls and **32 of 32** synthesis calls. Reasoning and
extraction were capped on 24 of 32 questions each.

So the multi-role arm was starved of output budget at nearly every stage, while single-pass RAG had
one 192-token call for the whole answer. The finding that five roles produce lower sentence-level
citation support (4.1% vs. 20.3% under BART) is therefore confounded with the token cap, and a
reviewer will say exactly that. As written, the pilot cannot support the claim it is asked to
support.

Either re-run with a larger cap (512 or 1,024 tokens per call — cheap on 32 questions), or state
plainly that the pilot measures the joint effect of staging *and* a per-call budget that truncates
four of five stages, and drop the causal language.

### B4. The most interesting pilot condition is in the table and never discussed

Table 5 includes a **concise direct** arm: 17.7% / 18.8% claim coverage at **193 tokens** per
question, versus 19.8% / 18.8% for single-pass RAG at **985 tokens** and 15.6% / 20.8% for five
roles at **3,489 tokens**. The text never mentions it.

That row is the paper's sharpest finding: **the cheapest condition matches the most expensive one
on claim coverage.** For a track that lists "cost, latency and sustainability of LLM and agentic
workflows" as a topic, this deserves a paragraph, not silence. It also gives you a Pareto framing:
plot claim coverage against tokens for the three conditions and the argument makes itself.

### B5. Statistical labelling is wrong in one place

§4.3: "two-sided **signed-rank** tests using **exact sign permutations** of nonzero differences."
Those are different tests. A sign-flip permutation test uses only the signs; the Wilcoxon
signed-rank test uses ranks. Either say "paired sign-flip permutation test" or actually run
Wilcoxon. A statistically literate reviewer will flag this, and it undermines confidence in the
rest of the analysis.

### B6. The judge evidence is thin and should be framed as exploratory

Fifty paired questions per checkpoint, 13 tests after dropping one empty cell, **2 significant
after Holm**. That is a weak evidentiary base for "Qwen2.5 3B improved on both judge outcomes."
It is fine to report — but say "2 of 13 comparisons survived correction," and call the section
exploratory. Right now §5.3 reads more confident than 2/13 supports.

Also: report the match rate. You matched 350 GPT-4.1 and 375 Llama rows against a 30,000-item
pool; the reader cannot tell whether matching was clean or whether 120-character truncation caused
silent mismatches.

### B7. Missing methodological facts

- **How many unique questions** were in the main evaluation? "30,000 answers per configuration" is
  stated, but the number of distinct questions, and whether both systems answered the identical
  question set, is never given. This is essential.
- **Retrieval quality is never measured.** For a paper arguing about grounding, no retrieval
  recall/precision, no fraction of questions where retrieval returned anything usable. The
  OpenThoughts component especially — it is a math/code reasoning corpus, and retrieving
  "problems, reasoning traces, and solutions" from it to explain, say, why the sky is blue needs
  justification, not just a citation.
- **How were Wikipedia page titles derived** from the question? Unspecified.
- **No variance for the main metrics.** `non_llm_metrics_output/` has standard deviations (e.g.,
  ROUGE-1 SD ≈ 0.079). Table 2 reports means only. Add SDs or CIs; it costs one column.
- **The Gemma 7B checkpoint is unidentified.** "The exact Gemma 7B checkpoint identifier could not
  be verified from the retained artifacts" is a reproducibility red flag in a paper whose
  Reproducibility paragraph claims complete artifacts. Resolve it (`google/gemma-7b-it`) before
  submitting.

### B8. §4.4 (human-rating audit) should be cut

Three hundred displays, 297 truncated at 120 characters, κ = 0.162 ("slight"), zero non-blank
references. The subsection reports no human ratings, only a forensic account of why they are
unusable. It invites the question "did you do a human study?" and answers it badly. Replace with
one sentence in Limitations and spend the ~0.35 page on the length-controlled analysis.

---

## C. Section-by-section

**Title.** "Architectures" invites the reading "model architectures," which is wrong — both systems
use the same checkpoint. Prefer "orchestration" or "workflow design." The title also omits the
actual contribution (cost and grounding penalties). Consider: *Staged Multi-Agent Orchestration for
Plain-Language Answers: Reference-Overlap Gains Come with Grounding and Cost Penalties.*

**Abstract.** Four results in 182 words, none of them the length confound. It also says "Two
language-model judges favored the multi-agent system on some checkpoints and differed on others" —
accurate but so hedged it conveys nothing. Restructure around one claim.

**§1 Introduction.** The legislative-seat/chairs example is good but never returns; either use it as
a running example through the results or cut it. The contribution list does not mention cost,
grounding, or the length confound — the three things that actually distinguish the paper.

**§2 Related Work.** Thin: two paragraphs, ~250 words, 11 citations. Missing the work that would
both situate and protect you:
- **Agentless** (Xia et al., 2024) — shows simple single-pass pipelines beat complex agentic
  scaffolds. Directly supports your finding; not citing it looks like unawareness of the strongest
  prior result in your own direction.
- **"Why Do Multi-Agent LLM Systems Fail?"** (Cemri et al., 2025) — a taxonomy of orchestration
  failure modes; would let you interpret the citation-support collapse.
- Chain-of-thought (Wei et al., 2022) and least-to-most (Zhou et al., 2023) — the decomposition
  baseline your workflow implicitly claims to improve on.
- AutoGen / CAMEL — the multi-agent frameworks you are not using but should position against.
- Any work on **length bias in overlap metrics** — you need it to make §B1 an argument rather than
  an admission.

That is 5–8 references, ~0.2 page.

**§3 Systems.** "Systems" is an unusual section name; "Approach" or "System Design" is standard.
The retrieval description is good and specific. The execution paragraph ("Breakdown, analysis,
synthesis, and writing formed four generation stages. Each question still required generation in
five roles") is repetitive — say it once.

**§4 Evaluation.** The "archived / retained artifacts" register is used 14 times across the paper
("the archived runs," "the retained Llama excerpts," "the archived summaries," "the archived
loader"). It reads like a forensic reanalysis of someone else's data and undercuts the paper's
ownership of its own experiments. Use "we generated / we evaluated," and reserve "archived" for the
one place it is genuinely needed (the human rating sheet, which you should cut anyway).

**§5 Results.** Subsection headings are declarative sentences ("The staged outputs were shorter at
every checkpoint"). Common in ML, unusual for LNCS; acceptable, but consider noun phrases. More
importantly, §5.1 and §5.2 must be merged or explicitly linked — as separate subsections they
invite the reader to treat length and overlap as independent findings.

§5.1: "Their mean lengths were close in the five-agent configuration" — give the numbers
(100.3 and 100.4 words). Vague where precision is free.

§5.2: "The metrics measure similarity to community references and give limited information about
factual support or reader comprehension" — true, but it is a disclaimer where an analysis belongs.
Replace with the P/R decomposition and the ρ = 1.00 correlation.

The 400–600-character adherence result (151 of 300, i.e. **half** of five-agent answers outside the
target) is stranded as the last sentence of §5.4, disconnected from everything. It belongs in
§5.1 and it matters: if only 50% comply, "the writing prompt requested brevity" needs care, because
the reduction comes from the pipeline as much as the instruction.

**§6 Pilot.** Discuss the concise-direct arm (§B4). Caveat truncation (§B3). Note that n = 32
gives very wide intervals — state the power limitation once.

**§7 Discussion.** "The clearest result is the combination of shorter outputs and greater reference
overlap across checkpoints. … fitting a short format and covering reference content are distinct
goals." This is the sentence a reviewer will quote back at you. Given ρ = 1.00, they are not
distinct here — one is causing the other. Rewrite.

**§8 Conclusion.** "Across 7 checkpoints, the retrieval-assisted five-agent ELI5 system produced
shorter explanations and achieved higher reference overlap than direct prompting." Overstates on
two counts: the comparison bundles retrieval, staging, and brevity; and the overlap gain is
length-mediated. Add the qualifier.

**Reproducibility paragraph.** Claims the analysis "uses per-configuration reference-metric
summaries," which is accurate — but the 30,000-item generations referenced in `_meta`
(`inferences_final/*.csv`) are not in this repository, so a reader cannot reproduce the paired
analysis. For double-blind submission, provide an anonymized repository. `non_llm_metrics_output/`
alone is not sufficient.

---

## D. Tables, figures, typography

1. **Table 1 — column collision.** "Requests per question" overruns into "One"; the row reads
   `Requests per question One | Five in four batch stages`. Widen column 1 or shorten the label.
2. **Table 3 — column collision.** "Pairs" and "Mean scores" are jammed: `50 0.225 → 0.285`. Add
   `\setlength{\tabcolsep}` or split "Mean scores" into two columns.
3. **Table 3 — scale ambiguity.** Δ = +0.060 (0–1 scale) sits beside Δ = +1.38 (1–10 scale) with no
   visual distinction. Change the header to "Δ (native units)" or footnote it.
4. **Table 4 — alignment and sign inconsistency.** Values are right-aligned in wide columns while
   headers are centred, so data appears shifted relative to its heading. Worse, the minus signs are
   inconsistent: Table 3 uses math minus (`−0.015`), Table 4 uses hyphen-minus (`-0.20`). Use `$-$`
   or `siunitx` throughout.
5. **Table 5** has no uncertainty. Give CIs for coverage and support, or note explicitly that only
   the differences carry intervals.
6. **Float packing.** Pages 1, 2, 3, 7, and 10 each end with 20–35% whitespace. Roughly 1.3 pages
   wasted against a hard 12-page limit. Re-tune float placement (`[t]` → `[!tb]`, `\usepackage{placeins}`,
   or move Fig. 1 earlier so it lands on p. 2).
7. **Figure 2 legend** overlaps the plot area; move it below the axis or reduce to a single row.
8. **Figure 3** uses two different x-scales in adjacent panels with connecting lines. The caption
   warns about it, but consider separate panels with a shared zero and explicit ranges.
9. **Naming inconsistency.** "Gemma 2 2B-IT" and "Gemma 7B-IT" are different model generations
   presented as siblings. Use "Gemma-2-2B-IT" and "Gemma-1-7B-IT," or footnote the generation.
10. **"approximately 30,000 answers per configuration"** — it is 30,000 for all but one
    configuration (29,999). Say so; "approximately" implies uncertainty you do not have.
11. **Numerals in the abstract** ("7 language-model checkpoints") — LNCS style prefers words in
    running text. Minor.

---

## E. References

23 entries. Issues:

- **Ref. 1** renders as "Ragas" — the `.bst` lowercased it. Change `title={RAGAS: ...}` to
  `title={{RAGAS}: ...}`.
- **Ref. 10 (vLLM)** is cited as arXiv; it appeared at SOSP 2023. Cite the published version.
- **Ref. 20 (ELI5 dataset)** cites a Hugging Face mirror with no year and no access date. Cite Fan
  et al. for the benchmark and the mirror as a secondary note, with `urldate`.
- **Ref. 12** author "Yih, W.t." should be "Yih, W.-t."
- Add the five to eight works listed in §C.

---

## F. What the paper should say

The material supports a genuinely useful, honest paper. Proposed through-line:

> Staged multi-agent orchestration is widely assumed to improve answer quality. We test it at scale
> (7 checkpoints, 30,000 answers each) against a single-pass baseline and find that it reliably
> shortens answers and raises reference-overlap metrics — but the overlap gain is a **near-perfect
> monotone function of the length reduction** (ρ = 1.00 across checkpoints), and it is driven by
> BERTScore precision (+0.094) rather than recall (+0.029), i.e. by saying less rather than covering
> more. In a fixed-evidence pilot the same workflow costs **3.5× the tokens** and produces **5× lower
> sentence-level citation support**, while a *single-pass* condition matches its claim coverage at
> **1/18th the token cost**. Judge-based gains are checkpoint-specific and survive correction in only
> 2 of 13 comparisons.

That is a paper with a thesis, a clean method, a surprising result, and an actionable recommendation.
It also lands squarely in the special track's "cost, latency and sustainability" and "benchmarks and
evaluation methodologies" topics. The current version has all the evidence for this argument but
organizes it as if the opposite were true.

---

## G. Prioritized plan for the 9 days

**Must do (else reject risk is high)**

| # | Task | Effort |
|---|---|---|
| 1 | Resolve the AI-disclosure conflict (§A1) | 1 h, decision |
| 2 | Length-matched baseline: add the 400–600 char instruction to `baseline_vllm.py`, run 2–3 checkpoints × 500 q (§B1) | 1 day compute |
| 3 | Add BERTScore P/R + ρ = 1.00 analysis and rewrite §5.1–5.2, §7, §8 (§B1) | 1 day |
| 4 | Re-run pilot with 512-token cap, or caveat truncation explicitly (§B3) | 4 h |
| 5 | Rewrite abstract, intro contribution list, conclusion around §F | 4 h |
| 6 | Fix Table 1 / Table 3 / Table 4 collisions and sign inconsistency (§D) | 2 h |
| 7 | Fix float packing to recover ~1 page (§D6) | 2 h |

**Should do**

| # | Task | Effort |
|---|---|---|
| 8 | Discuss the concise-direct pilot arm + add a coverage-vs-token Pareto plot (§B4) | 3 h |
| 9 | Cut §4.4 to one limitation sentence (§B8) | 1 h |
| 10 | Add 5–8 references (§C) | 2 h |
| 11 | Relabel the permutation test correctly (§B5); report 2/13 significant (§B6) | 1 h |
| 12 | Add SDs/CIs to Table 2; state unique-question count; identify the Gemma 7B checkpoint (§B7) | 3 h |
| 13 | Anonymized code/data repository (§C) | 2 h |

**If time permits**

| # | Task | Effort |
|---|---|---|
| 14 | 2×2 factorial ablation: retrieval × staging (§B2) | 2 days |
| 15 | Measure retrieval quality (§B7) | 1 day |

Items 2, 3, and 5 are the difference between a likely reject and a credible submission. Item 2 is
also the one that could change the paper's conclusion — which is precisely why it is worth running
before the deadline rather than after.

---

# Appendix: comparison with the June manuscript

The June manuscript is `paper/main.tex` + `paper/sections/*.tex` (all dated 14 Jun), built to
`paper/main.pdf` and mirrored verbatim at `PAPER/main.pdf` (identical md5, **18 pages** in
`\documentclass{article}` with 1-inch margins). The `paper/archive/` subdirectories are all
November-dated drafts of the two current papers, not the June one.

**Recommendation: submit the November (architecture) paper, not the June one.** The June manuscript
cannot be submitted in its current state — not because it is weaker rhetorically (it is stronger),
but because it asserts a result that the authors' own data refutes.

## Why the June manuscript is not submittable

### 1. The human-evaluation claim is unsupported by its own rating sheet

The abstract, introduction, discussion, and conclusion all state that human raters "confirm"
accuracy and completeness gains (+10.3% to +16.0% and +9.0% to +17.8%). The rating sheet
(`human_evaluation/evaluation_sheet.csv`) does not support this:

| Field | Length distribution across 150 rows |
|---|---|
| `answer_A` | 148 rows exactly **120 characters**, 2 rows 42 characters |
| `answer_B` | 149 rows exactly **120 characters**, 1 row 42 characters |
| `reference` | **all 150 rows empty** |

Raters judged 120-character prefixes that end mid-sentence (e.g. `… Sometimes, if `), with no
reference answers at all. These counts reproduce the November paper's audit exactly (297 truncated,
3 fallbacks, 0 non-blank references), so the two manuscripts already disagree on a documented fact.

This is a research-integrity issue rather than a methodological one. The June paper's most
prominent claim, repeated in four sections, is that human evaluation validates the automated
results. It does not.

### 2. The length analysis argues the opposite of what the data shows

June §"Output Length Analysis" says:

> "This rules out the hypothesis that ROUGE gains are solely due to increased verbosity."

That is a strawman — no one claims verbosity inflation. The actual confound is that shortening
*toward reference length* raises overlap. The section then reports **r = −0.99 between word count
and ROUGE-1** across the seven multi-agent configurations and interprets it as evidence of
"structurally concise" quality. That correlation *is* the confound. It even notes that
"whether this property is specific to the architecture requires comparison with baseline
length-ROUGE dynamics" — the exact comparison it never runs. The between-condition analysis
(ρ = 1.00 between Δlength and ΔROUGE, Appendix §B1) fills that gap, and it does not favour the
paper's reading.

The TTR argument has the same defect: TTR is mechanically length-dependent, so 0.62 vs. 0.38 at
108 vs. 334 words is an artifact, not evidence of "more varied and focused explanations."

### 3. All per-checkpoint comparisons are unpaired

June uses marginal bootstrap CI overlap ("Yes / Partial / No") as its significance test. Comparing
two marginal intervals is not a valid test for a paired design. November's paired reanalysis shows
how much this matters: Llama 3.2 1B on the Llama judge reads **4.64 → 4.74 (+2.2%)** unpaired in
June, but **4.44 → 4.44 (+0.00)** on 25 matched pairs in November. The June numbers are not wrong,
they are comparing different question sets.

### 4. Factual errors a reviewer will catch

- **"reduces inference calls from O(N) to O(1)"** (abstract, intro, methodology, conclusion).
  Batching makes the number of *dispatch* calls constant; total generation calls remain 5 per
  question. November states this correctly ("Each question still required generation in five
  roles"). As written it is a misleading complexity claim.
- **"twelve evaluation metrics"** — the metric table reports eight.
- **"approximately 66,000 samples"** — 14 configurations × 30,000 samples = 420,000.
- **"100% success rate"** — undefined; no failure criterion is stated.
- **"gains largest on 1B–3B models"** — contradicted by Gemma 7B-IT (+25.0% on GPT-4.1), which the
  paper notices and explains away post hoc.

### 5. Format

18 pages in `article` at 1-inch margins. The LNCS text block is 12.2 × 19.3 cm versus roughly
16.5 × 22.9 cm here, so the same content runs to roughly **24–28 LNCS pages** — more than twice the
12-page limit.

## What the June manuscript has that November lacks

Worth porting before you discard it:

1. **Per-model tables with bootstrap CIs** for both judges — more informative than November's
   matched-pair table alone. Report both.
2. **The failure-mode paragraph** (discussion §"Failure Cases"): breakdown agents producing vague
   queries → irrelevant retrieval; synthesis agents misjudging retrieval quality → suboptimal
   strategy. This is the most concrete mechanistic insight in either manuscript and November has
   nothing equivalent.
3. **The unvalidated-strategy admission**: "without logged strategy distributions per question,
   this remains unvalidated." Good epistemic hygiene; November should carry the same caveat for the
   synthesis stage.
4. **The word-count figure** and the latency/throughput table (29.64 s average generation).
5. **The "why larger models gain less" hypothesis** — worth stating as a hypothesis, not a finding.

## Bottom line

| | June | November |
|---|---|---|
| Rhetorical strength | High | Moderate |
| Claims match data | **No** | Mostly |
| Statistical method | Unpaired, CI-overlap | Paired, permutation + Holm |
| Grounding / citation evaluation | None | Yes (pilot) |
| Cost / token analysis | None | Yes |
| Fits 12-page LNCS limit | No (~24–28 pp.) | Yes (12 pp., no slack) |
| Submittable as-is | **No** | No, but fixable |

Use November as the base. Port June's per-model CI tables, its failure-mode paragraph, and its
word-count figure. Delete every human-evaluation claim from June; the 120-character truncation means
there is no salvageable human result, and §4.4 of November should be reduced to a one-sentence
limitation rather than an audit.
