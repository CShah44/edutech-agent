# Citation handoff in two-stage retrieval-augmented generation

The experiment directory contains the [frozen analysis protocol](protocol.md), generation scripts, sentence-level scoring, paired inference, and an independent evaluation packet builder. This is an internal research artifact. The benchmark uses publicly released ALCE passages and questions. The gateway receives the questions and retrieved passages used for generation. Gold references enter scoring only.

## Reproduce the experiment

Run from the education project directory. The examples refer to existing results for the two original ELI5 exclusions. Use a fresh output directory for a rerun.

```sh
runner=controlled_eli5/citation_handoff
artifacts=../../output/citation-handoff-rerun
earlier=../../output/controlled-eli5
mkdir -p "$artifacts"

curl -fL https://huggingface.co/datasets/princeton-nlp/ALCE-data/resolve/main/ALCE-data.tar \
  -o "$artifacts/ALCE-data.tar"
tar -xOf "$artifacts/ALCE-data.tar" ALCE-data/eli5_eval_bm25_top100.json > "$artifacts/eli5.json"
tar -xOf "$artifacts/ALCE-data.tar" ALCE-data/asqa_eval_gtr_top100.json > "$artifacts/asqa.json"
python3 "$runner/generate.py" freeze "$artifacts/eli5.json" "$artifacts/asqa.json" \
  "$artifacts/snapshot.json" --exclude "$earlier/snapshot.json" "$earlier/cue-snapshot.json"
```

Run the first two commands with Ollama available on the GPU host. Use the attached gateway instructions to load `GATEWAY_KEY` on the machine with the local gateway. Set `CITATION_GATEWAY_MODEL` to the Nemotron Bolt model from its live catalog. Copy the frozen snapshot and the experiment scripts on both machines, then gather completed generation and manifest files before scoring.

```sh
python3 "$runner/generate.py" run "$artifacts/snapshot.json" "$artifacts/llama.jsonl" \
  llama3.2:latest --backend ollama --workers 2
python3 "$runner/generate.py" run "$artifacts/snapshot.json" "$artifacts/mistral.jsonl" \
  mistral:latest --backend ollama --workers 2
python3 "$runner/generate.py" run "$artifacts/snapshot.json" "$artifacts/nemotron.jsonl" \
  "$CITATION_GATEWAY_MODEL" --backend gateway --workers 3
python3 "$runner/reorder.py" "$artifacts/snapshot.json" \
  "$artifacts/nemotron.jsonl" "$artifacts/nemotron-reordered.jsonl"
```

Generation writes newline-delimited JSON and is resumable in place with the original runner and settings. Manifest hashes identify the snapshot and scripts that generated each model panel. The scorer verifies the prompt digest of every call before inference. Scoring requires CUDA, PyTorch, Transformers, and locally cached NLI checkpoints. The run used BART-large-MNLI at `d7645e127eaf1aefc7862fd59a17a5aa8558b8ce` and RoBERTa-large-MNLI at `2a8f12d27941090092df78e4ba6f0928eb5eac98`.

```sh
for entry in bart:facebook/bart-large-mnli roberta:roberta-large-mnli; do
  label=${entry%%:*}
  checkpoint=${entry#*:}
  python3 "$runner/evaluate.py" "$artifacts/snapshot.json" "$artifacts/$label-scores.jsonl" \
    "$checkpoint" "$artifacts/llama.jsonl" "$artifacts/mistral.jsonl" "$artifacts/nemotron.jsonl"
  python3 "$runner/evaluate.py" "$artifacts/snapshot.json" "$artifacts/$label-reordered.jsonl" \
    "$checkpoint" "$artifacts/nemotron.jsonl" --reordered "$artifacts/nemotron-reordered.jsonl"
done
python3 "$runner/analyze.py" "$artifacts/snapshot.json" "$artifacts/summary.json" \
  "$artifacts/bart-scores.jsonl" "$artifacts/roberta-scores.jsonl" \
  --reordered "$artifacts/bart-reordered.jsonl" "$artifacts/roberta-reordered.jsonl"
python3 "$runner/audit.py" packet "$artifacts/snapshot.json" "$artifacts/bart-scores.jsonl" \
  "$artifacts/blinded-packet.json" "$artifacts/audit-key.json" \
  --human-csv "$artifacts/human-audit.csv"
```

Keep the audit key separate from the blinded packet. Set `CITATION_JUDGE_MODEL` to Gemini 3.1 Flash-Lite from the live gateway catalog. Gemini 2.5 Flash and Gemini 3.5 Flash returned HTTP 429 during initial runs. Their incomplete ratings were excluded. The independent audit uses batches of up to eight answers from distinct questions. The archived judge records identify the task IDs present in each batch.

```sh
python3 "$runner/audit.py" judge "$artifacts/blinded-packet.json" \
  "$artifacts/judge-ratings.jsonl" "$CITATION_JUDGE_MODEL" \
  --batch-size 8 --min-request-interval 16
python3 "$runner/audit.py" summarize "$artifacts/judge-ratings.jsonl" \
  "$artifacts/audit-key.json" "$artifacts/audit-summary.json"
python3 "$runner/plot.py" "$artifacts/summary.json" "$artifacts/citation-support-effects.png"
```

For human ratings, the question and answer context may resolve pronouns or abbreviations. Mark a sentence as supported only if at least one listed passage independently supports all factual assertions in the target sentence. Use the supplied passages as the evidentiary basis and retain the task and sentence identifiers.

## Closest prior work

| Source | Relationship to the experiment |
| --- | --- |
| [Fierro et al., ACL 2024](https://aclanthology.org/2024.acl-long.615/) | Plan-based models generate attributed answers and transfer to ALCE. Cited planning and ALCE transfer are established. |
| [Wu et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.459/) | Appendix E maps document numbers after filtering and restores final-answer citations to the original convention. ID translation is established. The present comparison measures the cost of handing unchanged numbers from a plan to a writer with a different mapping. |
| [Xia et al., Findings of NAACL 2025](https://aclanthology.org/2025.findings-naacl.55/) | ReClaim interleaves source selection and claim generation to improve attribution. Its intervention changes which source is selected before each sentence. |
| [Xu et al., ACL 2025](https://aclanthology.org/2025.acl-long.1574/) | CiteEval emphasizes evaluation of attribution in the full context. The primary score here follows the earlier controlled study's individual-passage criterion and has narrower scope. |
| [Zhang et al., Stable-RAG](https://arxiv.org/abs/2601.02993) | Estimates instability when the order of retrieved documents changes. The primary comparison here keeps text and order fixed while changing the mapping between labels and passage identities. |
| [Buchmann and Gurevych, TACL 2026](https://aclanthology.org/2026.tacl-1.66/) | Separates missing from incorrect citations and tests efficient mitigation. The original-mapping diagnostic here addresses errors involving names that were valid in an earlier generation stage. |
| [van Dort and Heuss, 2026](https://arxiv.org/abs/2606.28358) | Uses activation interventions to study how retrieval-augmented models select citations. The present experiment supports behavioral claims about source support under two mappings. |

The candidate contribution is a controlled measurement of citation-label mismatch across stages, plus a paired diagnostic that tests whether the same claim and marker would be supported under the earlier mapping. Translation serves as a low-cost intervention. The experiment supports claims about two benchmark formats, specific model checkpoints and a controlled reassignment of five numeric labels. The literature comparison is targeted, and the evidence should be interpreted within that scope.

The analysis also includes descriptive checks added after the initial Nemotron block was scored. The link-level checks measure valid citation links per sentence and the fraction of valid links whose passages individually entail the citing sentence, with zero for answers without valid links. The exact-text check counts supported sentences among unique, citation-stripped sentences shared between the two outputs for a question and generator. This subset is selected using the observed outputs.
