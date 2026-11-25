# Controlled ELI5 experiment

This experiment compares direct explanation, single-pass retrieval-augmented generation (RAG), draft revision, and explicit evidence planning on the same Explain Like I'm Five (ELI5) questions. The archived five-role pipeline is analyzed separately in the manuscript. Its earlier baseline comparisons change retrieval, prompting, and inference structure together.

The primary contrast is evidence plan minus draft revision on the fraction of answer sentences entailed by an in-range cited passage. Reference-claim coverage and the comparison to single-pass RAG are secondary. Both two-call methods receive the same source passages and token cap on each call. The analysis resamples question IDs, retaining both checkpoints per question. It treats evidence subgroup comparisons as exploratory.

## Reproduce the run

Run these commands from `PROJECT_FILES/EDUCATION_MULTI_AGENT`. Replace the example artifact directory with a fresh directory for an independent rerun.

```sh
artifacts=../../output/controlled-eli5
mkdir -p "$artifacts"
curl -fL https://huggingface.co/datasets/princeton-nlp/ALCE-data/resolve/main/ALCE-data.tar \
  -o "$artifacts/ALCE-data.tar"
tar -xOf "$artifacts/ALCE-data.tar" ALCE-data/eli5_eval_bm25_top100.json \
  > "$artifacts/eli5_eval_bm25_top100.json"
python3 controlled_eli5/run.py freeze "$artifacts/eli5_eval_bm25_top100.json" "$artifacts/snapshot.json"
python3 controlled_eli5/run.py run "$artifacts/snapshot.json" "$artifacts/generations"
```

The source JSON SHA-256 is `ae5f0d4333668b19390eb0c878def2a673971aa9190d5c02a30a87a6a867ca1e`. The snapshot stores eligibility, the sampling seed, all selected row IDs, the original reference claims, and the five retrieved passages per question. Only passage titles and text enter the generation prompt. Keep the same generation directory when resuming a partially completed run.

Generation used Ollama 0.11.4 with the local `llama3.2:latest` and `mistral:latest` models on a GeForce RTX 2080 Ti. The model manifest IDs printed by Ollama were `a80c4f17acd5` and `6577803aa9a0`. The corresponding GGUF blob SHA-256 digests were `dde5aa3fc5ffc17176b5e8bdc82f587b24b2678c6c66101bf7da77af9f7ccdff` and `f5074b1221da0f5a2910d33b642efa5b9eb58cfdddca1c79e16d7ad28aa2b31f`.

Run scoring in a CUDA-capable environment with PyTorch and Transformers. The run used PyTorch 2.7.0 with CUDA 12.6 and Transformers 4.51.3. Cache the Hugging Face checkpoint weights before scoring. The BART-large-MNLI snapshot was `d7645e127eaf1aefc7862fd59a17a5aa8558b8ce`. The RoBERTa-large-MNLI snapshot was `2a8f12d27941090092df78e4ba6f0928eb5eac98`.

```sh
python3 controlled_eli5/score.py "$artifacts/snapshot.json" "$artifacts/generations" \
  "$artifacts/bart-scores.jsonl" facebook/bart-large-mnli
python3 controlled_eli5/score.py "$artifacts/snapshot.json" "$artifacts/generations" \
  "$artifacts/roberta-scores.jsonl" roberta-large-mnli
python3 controlled_eli5/sensitivity.py "$artifacts/snapshot.json" "$artifacts/expanded" \
  "$artifacts/generations/mistral-latest.jsonl" "$artifacts/generations/llama3.2-latest.jsonl"
python3 controlled_eli5/score.py "$artifacts/snapshot.json" "$artifacts/expanded" \
  "$artifacts/expanded-bart.jsonl" facebook/bart-large-mnli
python3 controlled_eli5/score.py "$artifacts/snapshot.json" "$artifacts/expanded" \
  "$artifacts/expanded-roberta.jsonl" roberta-large-mnli
python3 controlled_eli5/run.py freeze "$artifacts/eli5_eval_bm25_top100.json" \
  "$artifacts/cue-snapshot.json" --exclude "$artifacts/snapshot.json" --count 40 --seed 32117
python3 controlled_eli5/citation_cue.py "$artifacts/cue-snapshot.json" \
  "$artifacts/cue-generations/llama3.2-latest.jsonl" --workers 1
python3 controlled_eli5/score.py "$artifacts/cue-snapshot.json" "$artifacts/cue-generations" \
  "$artifacts/cue-bart-scores.jsonl" facebook/bart-large-mnli --methods plan plan_cue --batch-size 8
python3 controlled_eli5/score.py "$artifacts/cue-snapshot.json" "$artifacts/cue-generations" \
  "$artifacts/cue-roberta-scores.jsonl" roberta-large-mnli --methods plan plan_cue --batch-size 8
python3 wilcox_per_model.py > "$artifacts/archived-paired-audit.txt"
python3 controlled_eli5/analyze.py "$artifacts/snapshot.json" "$artifacts/bart-scores.jsonl" \
  "$artifacts/roberta-scores.jsonl" "$artifacts/archived-paired-audit.txt" "$artifacts" \
  paper/archive/controlled_revision/results-data.tex --bart-expanded "$artifacts/expanded-bart.jsonl" \
  --roberta-expanded "$artifacts/expanded-roberta.jsonl" --cue-snapshot "$artifacts/cue-snapshot.json" \
  --cue-bart "$artifacts/cue-bart-scores.jsonl" --cue-roberta "$artifacts/cue-roberta-scores.jsonl" \
  --cue-generations "$artifacts/cue-generations/llama3.2-latest.jsonl"
paper/archive/controlled_revision/compile.sh ../../output/archive/pdf/eli5-evidence-planning-internal.pdf
```

The score files contain sentence-level and reference-claim entailment scores. The analysis writes per-answer metric CSVs, a summary JSON, and the manuscript's result tables and interval-plot coordinates. A complete analysis requires all question, method, and checkpoint combinations.

The sensitivity run increases the first-pass allowance to 256 tokens in both two-call methods on the first 30 questions in the frozen sample order. It reuses uncapped first-pass outputs and only regenerates an answer when the intermediate text changed. Compare the two budget settings on these same 30 questions.

The citation-transfer follow-up uses separate questions and appends one instruction to the final writing call. The two arms consume the same notes per question. The main analysis motivated this exploratory prompt change. It was evaluated on questions that did not contribute to that analysis.

The LNCS manuscript is an AI-assisted internal research draft. PAKDD 2027 limits generative AI use in paper writing to grammatical correction and requires disclosure on the submission form. Consult the [PAKDD 2027 Author's Kit](https://pakdd2027.org/pages/calls/authors-kit) before preparing a submission.

## Fixed-evidence and passage-reranking pilots

The architecture and citation manuscripts use the frozen inputs in `output/v3-pilots/snapshot.json`
at the workspace root. The ELI5 pilot shares evidence and final length
instructions across its retrieval arms. The citation pilot reuses the
Llama 3.2 3B plans from the main citation handoff experiment and reranks
the same candidates before writing. Both use the locally served
`llama3.2:latest` checkpoint and score answers with the cached BART and
RoBERTa NLI models. The archived RoBERTa citation panel used 16-bit
precision. The other three archived panels used 32-bit precision.

From this project directory, generate into a fresh output directory:

```sh
pilot=../../output/v3-pilots
rerun=../../output/v3-pilots-rerun
plans=../../output/citation-handoff/llama.jsonl
runner=controlled_eli5/v3_pilots.py
mkdir -p "$rerun"
python3 "$runner" run eli5 "$pilot/snapshot.json" "$rerun/eli5.jsonl"
python3 "$runner" run handoff "$pilot/snapshot.json" "$rerun/handoff.jsonl" --plans "$plans"
for entry in bart:facebook/bart-large-mnli roberta:roberta-large-mnli; do
  label=${entry%%:*}
  checkpoint=${entry#*:}
  for study in eli5 handoff; do
    precision=float32
    if [ "$study/$label" = handoff/roberta ]; then precision=float16; fi
    python3 "$runner" score "$study" "$pilot/snapshot.json" \
      "$rerun/$study-$label.jsonl" "$rerun/$study.jsonl" "$checkpoint" \
      --precision "$precision"
  done
done
```

`python3 paper/generate_paper_results.py` regenerates the two
`pilot-results.tex` files from the frozen pilot and the existing
evaluation archives.
