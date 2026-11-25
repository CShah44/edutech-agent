# Citation handoff experiment

Working protocol recorded before generation. The experiment tests whether a change in the mapping from numeric citation labels to passages between planning and writing reduces citation support, and whether translating the note labels into the writer's numbering restores support.

## Design

- Sample 80 ALCE ELI5 BM25 questions and 40 ALCE ASQA GTR questions using seed 20261126. Exclude normalized question text from both earlier controlled ELI5 samples. Deduplicate within each release. Require reference claims or short-answer groups, as appropriate, and five nonempty, distinct retrieved passages. Retain the first five retrieved passages and their order. Balance four nonzero cyclic shifts of the five labels within each dataset, shuffling assignments with the same seeded RNG.
- For each question and generator, obtain a single evidence plan using the original labels. Reuse that exact plan in all four second-stage conditions. The writer sees the same question, titles, passage text and order, instructions and per-backend budget on every call. Randomize the call order per question.

| Condition | Writer passage labels | Plan labels in writer prompt |
| --- | --- | --- |
| Aligned | Original | Original |
| Stale | Shifted | Original |
| Translated | Shifted | Deterministically shifted by the same mapping |
| Stripped | Shifted | Numeric bracket markers removed |

- Model blocks are Llama 3.2 3B and Mistral 7B on Ollama and one live-catalog gateway model. Plan cap 160 and answer cap 160 on Ollama, with 3,072 tokens of context, seed 191 and temperature zero. The gateway cap is 256 per call to accommodate provider token accounting, at temperature zero. No switching of providers within a model block. Log reported model, finish reason and token usage. Use exact model names from runtime.
- All prompts and outputs can be recovered from the snapshot, code and generation log. Archive each completed call independently so a retry can reuse the same plan and completed arms. Successful empty or capped outputs remain in the evaluation. Transport failures are not scored as empty answers.

## Endpoints

- **Primary.** BART-large-MNLI sentence-level citation support, translated minus stale. A sentence counts as supported if it cites at least one passage and all indices are valid, and at least one cited passage individually entails the citation-stripped sentence at probability 0.5 or more. The answer score is the fraction of supported sentences, with zero for empty answers. Equal weights for questions and models on the full panel. The primary interval is a 95% percentile bootstrap stratified by dataset, resampling question IDs jointly across models and arms.
- **Secondary.** Stale minus aligned, translated minus aligned, stripped minus stale, and translated minus stripped. Report results by dataset and model and repeat all contrasts with RoBERTa-large-MNLI. Also report citation incidence, answer length and caps. Coverage uses reference-claim entailment for ELI5 and normalized short-answer alias containment per ASQA ambiguity group. These coverage metrics remain dataset-specific. They are incomplete proxies for answer content and correctness.
- **Mechanism.** Score the same answer sentences against cited passages under the current and original mappings. Among all sentences, report the share that are unsupported using the current mapping and supported using the original mapping. Compare that share between stale and translated. The alternate decode is a diagnostic for compatibility with the old labels. It cannot establish the internal source used by the generator. Separately report whether at least one of the five retrieved passages entails each sentence regardless of citations.
- **Limitations.** The benchmark intervention changes every label while preserving passage order. The experiment estimates behavior under that controlled intervention. Deployment frequency, other label formats and retrieval replacement are outside its measured scope. The original plan may omit citations or use other citation syntax. Keep such cases in the primary per-question analysis and report valid plan-marker frequency. The intervention only transforms numeric bracket markers recognized by the scorer.

## Supplementary checks

These checks were specified during generation before scoring or examining any treatment outcomes.

- **Display-order check.** For the gateway generator, run two additional writer calls per question using the same saved plan and old-to-new mapping. Present the passages in ascending order of their new labels. This physically changes their display order while giving each passage the same label as the primary shifted arms. Compare translated against stale in this display order, and compare the effect with the fixed-order pair within each question. Rotation preserves the passage set and models relabeling after a controlled reorder.
- **Independent evaluation.** Sample three questions per dataset and shift, for 24 questions. Use each generator's stale and translated answers. Blind the evaluator to generator, method and passage identifiers. For each sentence with valid citation markers, provide the question, the citation-stripped answer for context, and only its cited passages. Ask whether at least one cited passage independently supports the sentence. Uncited, invalidly cited and empty outputs receive zero under the main metric. Use the same paired bootstrap as the main analysis to report an independent Gemini-based sensitivity estimate. Export the same packet for human checking and keep the scoring key separate. The human packet is a deliverable even when human annotations are unavailable.
