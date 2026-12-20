import argparse
import csv
import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from torch import nn
from transformers import get_linear_schedule_with_warmup

from dataset import VERTICALS, WEIGHTS, batches, collate, prepare, read, training_rows
from model import PriceModel, marginal_loss

OUT = Path("output")
EPOCHS = 5
REVISION = "8aee6f818db9070b635a549580dc64dcfa03e39a"


@torch.inference_mode()
def predict(model, chats):
    model.eval()
    device = next(model.parameters()).device
    result = {c.chat_id: {"NONE": 1.0} for c in chats}
    for group in batches([c for c in chats if c.prices]):
        *inputs, _ = collate(group, device, model.pad_id)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(*inputs)
        for chat, probs in zip(group, logits.softmax(1).tolist()):
            # Одна цена может встречаться в нескольких сообщениях.
            scores = defaultdict(float)
            for price, p in zip(["NONE"] + chat.prices, probs):
                scores[price] += p
            result[chat.chat_id] = dict(scores)
    return result


def choose(scores, threshold):
    price = max((p for p in scores if p != "NONE"), key=scores.get, default="NONE")
    return price if scores[price] >= threshold else "NONE"


def evaluate(chats, scores, grid=(0.4,)):
    thresholds, metrics = {}, {}
    for vertical in VERTICALS:
        group = [c for c in chats if c.vertical == vertical]
        targets = sum(c.target != "NONE" for c in group)
        best = -1
        for threshold in grid:
            predicted = correct = 0
            for c in group:
                price = choose(scores[c.chat_id], threshold)
                predicted += price != "NONE"
                correct += price == c.target != "NONE"
            total = predicted + targets
            f1 = 2 * correct / total if total else 0.0
            if f1 > best:
                best = f1
                thresholds[vertical] = threshold
        metrics[vertical] = best
    return thresholds, metrics


def fit(model, train, val):
    device = next(model.parameters()).device
    groups = [
        {"params": model.encoder.parameters(), "lr": 2e-5},
        {"params": chain(model.price.parameters(), model.none.parameters()), "lr": 1e-4},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = len(batches(train)) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.1 * steps), steps)
    best = -1
    for epoch in range(EPOCHS):
        model.train()
        total = 0
        for group in batches(train, epoch):
            *inputs, gold = collate(group, device, model.pad_id)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(*inputs)
            loss = marginal_loss(logits, gold)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(group)

        _, metrics = evaluate(val, predict(model, val))
        macro = sum(metrics.values()) / len(metrics)
        print(f"Эпоха {epoch + 1}, loss {total / len(train):.4f}, macro-F1 {macro:.4f}")
        if macro > best:
            best = macro
            torch.save(model.state_dict(), OUT / "best.pt")


def write_answer(rows, scores, thresholds):
    answers = []
    for vertical, messages, _, chat_id in rows:
        price = choose(scores[chat_id], thresholds[vertical])
        buyer = (m["text"] for m in messages if not m["side"])
        if price != "NONE" and not any(price in text for text in buyer):
            raise ValueError(f"Цена отсутствует в сообщениях покупателя в {chat_id}")
        answers.append((chat_id, price))
    if len(dict(answers)) != len(rows):
        raise ValueError("Повторяющиеся chat_id в test")
    with (OUT / "answer.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(answers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", action="store_true", help="Использовать output/best.pt")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    if not args.predict and device == "cpu":
        raise RuntimeError("Для обучения нужна CUDA с поддержкой BF16")

    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    files = ("model.safetensors", "config.json", "tokenizer.json")
    if not all((WEIGHTS / name).exists() for name in files):
        snapshot_download(
            "deepvk/RuModernBERT-base",
            revision=REVISION,
            local_dir=WEIGHTS,
            allow_patterns=["*.json", "model.safetensors"],
        )

    rows = read("val")
    val = prepare(rows)
    model = PriceModel().to(device)
    if not args.predict:
        chats = prepare(training_rows(rows))
        train = [c for c in chats if c.prices and (c.target == "NONE" or c.target in c.prices)]
        fit(model, train, val)

    model.load_state_dict(torch.load(OUT / "best.pt", map_location="cpu", weights_only=True))
    # При равном F1 предпочитаем порог ближе к 0.4.
    grid = (0.4, 0.35, 0.45, 0.3, 0.5, 0.25, 0.55, 0.2, 0.6)
    thresholds, metrics = evaluate(val, predict(model, val), grid)
    macro = sum(metrics.values()) / len(metrics)
    result = {"thresholds": thresholds, "val_f1": metrics, "macro_f1": macro}
    print(f"Macro-F1 после подбора порогов {macro:.4f}")
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    test = read("test")
    write_answer(test, predict(model, prepare(test)), thresholds)


if __name__ == "__main__":
    main()
