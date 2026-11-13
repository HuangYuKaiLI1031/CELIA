#!/usr/bin/env python3
"""Evaluate structured CELIA VQA on a JSONL question bank."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import fmean
import sys

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runtime"))
from cyto_runtime import build_multimodal_preprocess, load_vqa_model

CANDIDATES = {
    "four_way": ("A", "B", "C", "D"),
    "hard_four_way": ("A", "B", "C", "D"),
    "yes_no_positive": ("Yes", "No"),
    "yes_no_negative": ("Yes", "No"),
}
PREFIX = "<|im_start|>system\nYou are a cytopathology assistant.<|im_end|>\n<|im_start|>user\n"


def read_questions(path: Path, excluded_datasets=()):
    groups = defaultdict(list)
    seen_ids = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_num, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if excluded_datasets:
                if not row.get("dataset_name"):
                    raise ValueError(f"{path}, line {line_num}: dataset_name is required for dataset exclusion")
                if row["dataset_name"] in excluded_datasets:
                    continue
            try:
                question_id, image, kind = row["id"], row["image"], row["question_type"]
                question = row["question"]
                choices = CANDIDATES[kind]
                reply = row["conversations"][1]["value"] if row.get("conversations") else row["answer"]
                answer = str(row.get("answer", reply)).split()[0].rstrip(".")
            except (KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"{path}, line {line_num}: invalid question or format ({exc})") from exc
            if answer not in choices:
                raise ValueError(f"{path}, line {line_num}: invalid answer {answer!r} for {kind}")
            if question_id in seen_ids:
                raise ValueError(f"{path}, line {line_num}: duplicate question id {question_id!r}")
            seen_ids.add(question_id)
            image_id = row.get("image_id", image)
            group = groups[image_id]
            if group and group[0]["image"] != image:
                raise ValueError(f"{path}, line {line_num}: conflicting image paths for {image_id!r}")
            group.append({
                "id": question_id, "image": image, "image_id": image_id, "question_type": kind,
                "question": question, "reply": reply, "expected_answer": answer,
                **{key: row[key] for key in ("dataset_name", "concept_id", "question_fingerprint") if key in row},
            })
    if not groups:
        raise ValueError(f"No questions found in {path}")
    return groups


def candidate_token_ids(tokenizer, device):
    token_ids = {}
    for kind, choices in CANDIDATES.items():
        tokens = [tokenizer(choice, add_special_tokens=False)["input_ids"] for choice in choices]
        if any(len(ids) != 1 for ids in tokens) or len({ids[0] for ids in tokens}) != len(choices):
            raise ValueError(f"Each answer for {kind} must map to a distinct single token")
        token_ids[kind] = torch.tensor([ids[0] for ids in tokens], device=device)
    return token_ids


@torch.inference_mode()
def predict_image(group, image_root, model, tokenizer, transform, prefix, token_ids):
    device = prefix.device
    with Image.open(image_root / group[0]["image"]) as image:
        pixels = transform(image.convert("RGB")).unsqueeze(0)
    pixels = pixels.to(device=device, dtype=next(model.vision.parameters()).dtype)
    visual = model.projector(model.vision(pixels)).expand(len(group), -1, -1)

    sequences, prompt_lengths = [], []
    for row in group:
        prompt = "\n" + row["question"] + "<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        reply_ids = tokenizer(row["reply"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        prompt_lengths.append(len(prompt_ids))
        sequences.append(torch.tensor(prompt_ids + reply_ids, dtype=torch.long))

    suffix = pad_sequence(sequences, batch_first=True, padding_value=tokenizer.pad_token_id).to(device)
    lengths = torch.tensor([len(seq) for seq in sequences], device=device)
    suffix_mask = (torch.arange(suffix.shape[1], device=device) < lengths[:, None]).long()
    prefixes = prefix.expand(len(group), -1)
    output = model.forward_with_visual(
        visual, prefixes, suffix, torch.full_like(suffix, -100),
        torch.ones_like(prefixes), suffix_mask, compute_loss=False,
    )

    predictions = []
    for index, row in enumerate(group):
        kind = row["question_type"]
        position = prefix.shape[1] + visual.shape[1] + prompt_lengths[index] - 1
        logits = output.logits[index, position, token_ids[kind]]
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite candidate logits for {row['id']!r}")
        choices = CANDIDATES[kind]
        answer = choices[int(logits.argmax())]
        predictions.append({
            **{key: value for key, value in row.items() if key not in {"question", "reply"}},
            "predicted_answer": answer, "correct": answer == row["expected_answer"],
            "candidate_scores": dict(zip(choices, logits.float().softmax(0).tolist())),
        })
    return predictions


def summarize(totals, correct):
    accuracies = {kind: correct[kind] / totals[kind] for kind in CANDIDATES if totals[kind]}
    return {
        "evaluated_questions": sum(totals.values()),
        "questions_by_type": {kind: totals[kind] for kind in CANDIDATES},
        "accuracy_by_question_type": accuracies,
        "four_format_mean_accuracy": fmean(accuracies.values()) if len(accuracies) == len(CANDIDATES) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="CELIA", choices=["CELIA"])
    parser.add_argument("--questions", type=Path, default=ROOT / "examples/vqa/questions.jsonl")
    parser.add_argument("--image-root", type=Path, help="Base for relative image paths (default: question file directory)")
    parser.add_argument("--language-model", type=Path, help="Local Qwen2.5-3B-Instruct directory")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--exclude-dataset", action="append", default=[], metavar="NAME",
                        help="Omit questions with this dataset_name (repeatable)")
    parser.add_argument("--output", type=Path, required=True, help="New JSON summary file")
    args = parser.parse_args()

    output = args.output.resolve()
    predictions = output.with_name(output.stem + "_predictions.jsonl")
    if output.exists() or predictions.exists():
        raise FileExistsError(f"Choose new output paths for {output} and {predictions}")
    groups = read_questions(args.questions, set(args.exclude_dataset))
    image_root = args.image_root or args.questions.resolve().parent
    model, tokenizer = load_vqa_model(ROOT, args.device, language_model_path=args.language_model)
    # The reference evaluator casts the full model, including floating-point buffers.
    model.to(dtype=next(model.projector.parameters()).dtype)
    device = next(model.parameters()).device
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer requires a padding or end-of-sequence token")
        tokenizer.pad_token_id = tokenizer.eos_token_id
    prefix = tokenizer(PREFIX, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    token_ids = candidate_token_ids(tokenizer, device)
    transform = build_multimodal_preprocess()

    totals, correct = Counter(), Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as cleanup:
        with predictions.open("x", encoding="utf-8") as stream:
            cleanup.callback(predictions.unlink, missing_ok=True)
            for group in groups.values():
                for row in predict_image(group, image_root, model, tokenizer, transform, prefix, token_ids):
                    kind = row["question_type"]
                    totals[kind] += 1
                    correct[kind] += row["correct"]
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        report = {
            "model": args.model, "evaluated_images": len(groups),
            "excluded_datasets": sorted(set(args.exclude_dataset)),
            **summarize(totals, correct), "predictions": str(predictions),
        }
        with output.open("x", encoding="utf-8") as stream:
            cleanup.callback(output.unlink, missing_ok=True)
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        cleanup.pop_all()
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
