"""Score completed ELI5 outputs with a locally cached NLI checkpoint."""

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from run import METHODS


CITATION = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")
POSTFIX = re.compile(r"([.!?])\s*((?:\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]\s*)+)(?=\s|$)")
BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=["“(]*[A-Z0-9])')
WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*|\d+(?:[.,]\d+)*")


def clean(text):
    return re.sub(r"\s+([,.!?;:])", r"\1", " ".join(CITATION.sub("", text).split()))


def split_sentences(text):
    # Attach immediate post-punctuation citation groups to the preceding sentence.
    text = POSTFIX.sub(lambda match: " " + match[2].strip() + match[1] + " ", text)
    lines = (line.strip() for line in text.splitlines() if line.strip())
    return [
        (clean(sentence), indices)
        for line in lines
        for sentence in BOUNDARY.split(line)
        if WORD.search(clean(sentence))
        for indices in [
            sorted({int(number) for group in CITATION.findall(sentence)
                    for number in re.findall(r"\d+", group)})
        ]
    ]


class Entailment:
    def __init__(self, checkpoint, batch_size, dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True, torch_dtype=dtype,
        ).eval().to("cuda")
        self.label = next(int(key) for key, value in self.model.config.id2label.items()
                          if value.casefold() == "entailment")
        self.batch_size = batch_size

    @torch.inference_mode()
    def predict(self, pairs):
        results = {}
        pairs = sorted(set(pairs), key=lambda pair: sum(map(len, pair)))
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            encoded = self.tokenizer(
                [premise for premise, _ in batch], [hypothesis for _, hypothesis in batch],
                max_length=512, truncation="only_first", padding=True, return_tensors="pt",
            ).to(self.model.device)
            probabilities = self.model(**encoded).logits.float().softmax(dim=-1)
            results.update(zip(batch, probabilities[:, self.label].tolist()))
        return results


def prepare(rows, items, methods):
    paired = []
    pairs = set()
    for row in rows:
        item = items[row["id"]]
        passages = [f"{doc['title']}\n{doc['text']}" for doc in item["docs"]]
        claims = item["claims"]
        evidence_pairs = [[(passage, claim) for passage in passages] for claim in claims]
        pairs.update(pair for choices in evidence_pairs for pair in choices)
        for method in methods:
            calls = row["calls"]
            text = calls[method]["text"]
            answer = clean(text)
            claim_pairs = [(answer, claim) for claim in claims] if answer else []
            pairs.update(claim_pairs)
            sentence_pairs = []
            for sentence, indices in split_sentences(text):
                valid = bool(indices) and all(1 <= index <= len(passages) for index in indices)
                choices = [(passages[index - 1], sentence) for index in indices] if valid else []
                pairs.update(choices)
                sentence_pairs.append((sentence, indices, choices))
            steps = [calls[method]]
            if method in ("plan", "plan_cue"):
                steps.insert(0, calls["notes"])
            if method == "revision":
                steps.insert(0, calls["rag"])
            paired.append({
                "id": row["id"], "model": row["model"], "method": method,
                "evidence_pairs": evidence_pairs, "claim_pairs": claim_pairs,
                "sentence_pairs": sentence_pairs, "words": len(WORD.findall(answer)),
                "empty": not bool(answer),
                "capped": calls[method]["termination"] == "length",
                "step_capped": steps[0]["termination"] == "length" if len(steps) == 2 else None,
                "prompt_tokens": sum(step.get("prompt_eval_count", 0) for step in steps),
                "output_tokens": sum(step.get("eval_count", 0) for step in steps),
                "server_seconds": sum(step.get("total_duration", 0) for step in steps) / 1e9,
            })
    return paired, pairs


def finish(row, probabilities):
    choices = row.pop("evidence_pairs")
    row["evidence_scores"] = [max(probabilities[pair] for pair in group) for group in choices]
    row["claim_scores"] = [probabilities[pair] for pair in row.pop("claim_pairs")]
    row["sentence_scores"] = [
        {"text": sentence, "citations": indices, "valid": bool(choices),
         "score": max((probabilities[pair] for pair in choices), default=0.0)}
        for sentence, indices, choices in row.pop("sentence_pairs")
    ]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("generation_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "plan_cue"), default=METHODS)
    args = parser.parse_args()
    items = {item["id"]: item for item in json.loads(args.snapshot.read_text())["items"]}
    rows = [json.loads(line) for file in sorted(args.generation_dir.glob("*.jsonl"))
            for line in file.read_text().splitlines()]
    if not rows:
        parser.error("No completed generation rows were found")
    score = Entailment(args.checkpoint, args.batch_size)
    print(f"Scoring {len(rows)} question–model pairs with {args.checkpoint}", flush=True)
    with args.output.open("w") as output:
        for start in range(0, len(rows), 20):
            prepared, pairs = prepare(rows[start:start + 20], items, args.methods)
            probabilities = score.predict(pairs)
            for row in prepared:
                output.write(json.dumps(finish(row, probabilities), ensure_ascii=False) + "\n")
            output.flush()
            print(f"Scored {min(start + 20, len(rows))}/{len(rows)} pairs", flush=True)


if __name__ == "__main__":
    main()
