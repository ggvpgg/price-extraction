import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import torch
from tokenizers import Tokenizer

from candidates import amount, candidates

VERTICALS = ("Goods", "Transport", "Realty", "Services")
WEIGHTS = Path("weights")


def read(split):
    path = Path("data") / f"{split}.csv"
    if not path.exists():
        with ZipFile("data.zip") as archive:
            archive.extract(path.name, path.parent)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [
            (r["vertical"], json.loads(r["payload"]), r.get("target"), r["chat_id"])
            for r in csv.DictReader(f)
        ]


def key(row):
    return tuple((m["side"], m["text"]) for m in row[1])


def training_rows(val):
    reserved = {key(r) for r in val}
    groups = defaultdict(list)
    for r in read("train"):
        groups[key(r)].append(r)
    return [
        group[0] for text, group in groups.items()
        if text not in reserved and len({r[2] for r in group}) == 1
    ]


@dataclass
class Chat:
    chat_id: str
    vertical: str
    target: str | None
    ids: list
    prices: list
    spans: list
    features: list


def encode(row, tokenizer):
    vertical, messages, target, chat_id = row
    text = vertical
    offsets = []
    for m in messages:
        text += "\n" + ("Продавец: " if m["side"] else "Покупатель: ")
        offsets.append(len(text))
        text += m["text"]

    enc = tokenizer.encode(text)
    if len(enc.ids) > 8192:
        raise ValueError(f"Слишком длинный диалог {chat_id}")

    prices, spans, units = [], [], []
    for j, match, price in candidates(messages):
        start = enc.char_to_token(offsets[j] + match.start())
        end = enc.char_to_token(offsets[j] + match.end() - 1)
        if start is None or end is None:
            raise ValueError(f"Не найдены границы цены в диалоге {chat_id}")
        prices.append(price)
        spans.append((start, end))
        units.append(bool(match["unit"]))

    values = [amount(p) for p in prices]
    maximum = max(values, default=0)
    features = [
        [math.log1p(x) / 16, x > 0 and x == maximum, unit, sum(v < x for v in values) / len(values)]
        for x, unit in zip(values, units)
    ]
    return Chat(chat_id, vertical, target, enc.ids, prices, spans, features)


def prepare(rows):
    tok = Tokenizer.from_file(str(WEIGHTS / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return [encode(r, tok) for r in rows]


def batches(chats, epoch=None):
    groups = []
    batch = []
    for chat in sorted(chats, key=lambda c: len(c.ids)):
        n = len(chat.ids)
        limit = min(32, 32 * 512**2 // n**2)
        if batch and len(batch) >= limit:
            groups.append(batch)
            batch = []
        batch.append(chat)
    if batch:
        groups.append(batch)
    if epoch is not None:
        random.Random(42 + epoch).shuffle(groups)
    return groups


def collate(chats, device, pad_id):
    size = len(chats)
    length = max(len(c.ids) for c in chats)
    width = max(len(c.prices) for c in chats)
    ids = torch.full((size, length), pad_id, dtype=torch.long)
    spans = torch.zeros(size, width, 2, dtype=torch.long)
    numeric = torch.zeros(size, width, 4)
    mask = torch.zeros(size, width, dtype=torch.bool)
    gold = torch.zeros(size, width + 1, dtype=torch.bool)
    for i, c in enumerate(chats):
        ids[i, : len(c.ids)] = torch.tensor(c.ids)
        n = len(c.prices)
        if n:
            spans[i, :n] = torch.tensor(c.spans)
            numeric[i, :n] = torch.tensor(c.features)
            mask[i, :n] = True
        gold[i, : n + 1] = torch.tensor([p == c.target for p in ["NONE"] + c.prices])
    return tuple(x.to(device) for x in (ids, spans, numeric, mask, gold))
