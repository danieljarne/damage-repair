"""Clean-teacher pool rows as LSP calibration / training / validation sequences.

BMAS calibrates and trains LSP on the dense model's own *greedy* answers with its own (boxed) prompt.
Here the sequences are rows of the clean-teacher pool the repair of the other narrowing methods
trains on (``noiseforgetting.sft_data``): the evaluation's prompt and system prompt (``prompt_ids``,
chat template applied) and the clean model's *sampled* completion (``completion_ids``, ending with the
turn terminator), with the held-out split already excluded by the pool. Loss positions are the
completion tokens, as in BMAS's ``SFTDataset`` (prompt labelled -100, terminator included).

The draw (``draw_rows``) is a function of the pool and a seed only:

- validation: ``n_val`` questions (``source_row_index``), one completion each, seeded;
- training: every remaining completion of the other questions, seeded order, cut at ``n_train``;
  so no validation question is ever trained on. A pool with fewer rows uses all of them (recorded);
  the step budget then takes more passes (``batch_plan``);
- Gram statistics / allocation use the first ``n_prep`` training rows (BMAS v2: the 2,048 rows its
  preparation saw are the prefix of its 6,144 training rows).

``collate``, ``batch_plan`` and ``plan_hash`` are copied from BMAS ``src/bmas/data.py`` @ dd8383f.
"""

from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import torch


def _labelled(row: dict) -> tuple[list[int], list[int]]:
    prompt, completion = list(row["prompt_ids"]), list(row["completion_ids"])
    return prompt + completion, [-100] * len(prompt) + completion


def row_length(row: dict) -> int:
    return len(row["prompt_ids"]) + len(row["completion_ids"])


class PoolDataset(torch.utils.data.Dataset):
    """Prompt tokens masked to -100; loss on completion tokens (incl. the terminating <|im_end|>)."""

    def __init__(self, rows: list[dict], max_len: int):
        self.items = []
        for row in rows:
            ids, labels = _labelled(row)
            if len(ids) > max_len:
                raise ValueError(f"pool row {row.get('completion_id')} has {len(ids)} > {max_len} tokens")
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def n_response_tokens(self, indices) -> int:
        """Tokens the loss sees for these examples (shifted labels: all response tokens)."""
        return sum(sum(1 for y in self.items[i][1][1:] if y != -100) for i in indices)


def draw_rows(rows: list[dict], *, n_val: int, n_train: int, n_prep: int, max_len: int,
              seed: int) -> tuple[dict[str, list[dict]], dict]:
    """Validation / training / preparation rows of one seeded draw, and a record of it."""
    usable = [r for r in rows if row_length(r) <= max_len]
    by_question: dict[int, list[dict]] = {}
    for row in sorted(usable, key=lambda r: r["completion_id"]):
        by_question.setdefault(int(row["source_row_index"]), []).append(row)
    questions = sorted(by_question)
    if len(questions) <= n_val:
        raise ValueError(f"{len(questions)} usable questions; need more than n_val={n_val}")
    rng = random.Random(seed)
    rng.shuffle(questions)
    val_questions, train_questions = questions[:n_val], questions[n_val:]
    val = [rng.choice(by_question[q]) for q in val_questions]
    train = [row for q in train_questions for row in by_question[q]]
    rng.shuffle(train)
    train = train[:n_train]
    if len(train) < n_prep:
        raise ValueError(f"{len(train)} training rows; need at least n_prep={n_prep}")
    record = {
        "seed": seed, "max_len": max_len, "pool_rows": len(rows), "usable_rows": len(usable),
        "dropped_overlength": len(rows) - len(usable), "usable_questions": len(questions),
        "n_val": len(val), "n_train_requested": n_train, "n_train": len(train), "n_prep": n_prep,
        "train_questions": len({r["source_row_index"] for r in train}),
        "val_completion_ids": [r["completion_id"] for r in val],
        "train_completion_ids": [r["completion_id"] for r in train],
        "train_response_tokens": sum(len(r["completion_ids"]) for r in train),
    }
    return {"val": val, "train": train, "prep": train[:n_prep]}, record


# ---------------------------------------------------------------- copied from bmas/data.py @ dd8383f

def collate(pad_id: int):
    def fn(batch):
        n = max(len(ids) for ids, _ in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, (x, y) in enumerate(batch):  # right padding: position 0 is the first real token
            ids[i, :len(x)] = torch.tensor(x)
            labels[i, :len(y)] = torch.tensor(y)
            mask[i, :len(x)] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
    return fn


def batch_plan(n: int, epochs: int, batch_size: int, seed: int) -> list[list[int]]:
    """Example indices of every optimiser step: a fresh seeded permutation per epoch.

    Depends only on (n, epochs, batch_size, seed), so every method sees exactly the same
    examples in the same minibatches for a given seed. A final partial batch is kept.
    """
    steps = []
    for e in range(epochs):
        perm = np.random.default_rng([seed, e]).permutation(n).tolist()
        steps += [perm[s:s + batch_size] for s in range(0, n, batch_size)]
    return steps


def plan_hash(plan: list[list[int]]) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
