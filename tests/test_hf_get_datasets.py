"""Regression: `ezpz.data.hf.get_hf_datasets` crashed on every call.

The body was lifted out of `examples/hf_trainer.main` and still referenced
that function's locals: `training_args.main_process_first(...)`,
`training_args.do_train/do_eval`, `config.max_position_embeddings`,
`evaluate`, and `itertools.chain` (never imported). The first one raised
`NameError` right after tokenizer loading, and the function had no `return`
even if it had got further. The old tests in `test_globus_streaming.py`
patched those names into the module with `create=True` and swallowed
exceptions, which hid the crash.

This runs the real pipeline on a local text file (no network): real
`datasets.load_dataset`, real `.map`, a tiny whitespace tokenizer.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ezpz.configs import HfDataTrainingArguments
from ezpz.data.hf import get_hf_datasets


class _WordTokenizer:
    """Whitespace tokenizer with a deterministic toy vocab."""

    model_max_length = 1_000_000

    def __call__(self, texts):
        ids = [[sum(map(ord, w)) % 97 + 1 for w in t.split()] for t in texts]
        return {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}


def _write_corpus(tmp_path):
    train = tmp_path / "train.txt"
    valid = tmp_path / "valid.txt"
    train.write_text(
        "\n".join(f"alpha beta gamma delta {i}" for i in range(40)) + "\n"
    )
    valid.write_text("\n".join(f"epsilon zeta eta {i}" for i in range(20)) + "\n")
    return train, valid


def _call(args, tmp_path, **kwargs):
    with patch(
        "ezpz.data.hf.AutoTokenizer.from_pretrained",
        return_value=_WordTokenizer(),
    ):
        return get_hf_datasets(
            args,
            tokenizer_name="whitespace",
            model_name_or_path=None,
            cache_dir=tmp_path / "cache",
            **kwargs,
        )


@pytest.mark.parametrize(
    "block_size, config",
    [
        (8, None),  # explicit block_size, no model config
        (None, SimpleNamespace(max_position_embeddings=8)),  # capped by config
    ],
)
def test_get_hf_datasets_end_to_end_local_files(tmp_path, block_size, config):
    train, valid = _write_corpus(tmp_path)
    args = HfDataTrainingArguments(
        train_file=str(train),
        validation_file=str(valid),
        block_size=block_size,
        max_eval_samples=3,
    )

    train_ds, eval_ds, tok = _call(
        args, tmp_path, do_train=True, do_eval=True, config=config
    )

    assert isinstance(tok, _WordTokenizer)
    # 40 lines x 5 words = 200 tokens -> 25 blocks of 8.
    assert len(train_ds) == 25
    assert len(eval_ds) == 3
    row = train_ds[0]
    assert len(row["input_ids"]) == 8
    assert row["labels"] == row["input_ids"]


def test_get_hf_datasets_skips_unrequested_splits(tmp_path):
    train, valid = _write_corpus(tmp_path)
    args = HfDataTrainingArguments(
        train_file=str(train), validation_file=str(valid), block_size=8
    )
    train_ds, eval_ds, _ = _call(args, tmp_path)
    assert train_ds is None
    assert eval_ds is None


def test_get_hf_datasets_honours_custom_split_names(tmp_path):
    # Loading/tokenizing used train_split_name, but the train branch
    # indexed the literal "train" -> ValueError for any other name.
    train, valid = _write_corpus(tmp_path)
    args = HfDataTrainingArguments(
        train_file=str(train),
        validation_file=str(valid),
        train_split_name="training",
        validation_split_name="dev",
        block_size=8,
    )
    train_ds, eval_ds, _ = _call(args, tmp_path, do_train=True, do_eval=True)
    assert len(train_ds) == 25
    # 20 lines x 4 words = 80 tokens -> 10 blocks of 8.
    assert len(eval_ds) == 10


def test_get_hf_datasets_clamps_max_samples_to_available_rows(tmp_path):
    # Grouping shrinks row counts, so a max_*_samples above the grouped
    # size must clamp rather than select out of range.
    train, valid = _write_corpus(tmp_path)
    args = HfDataTrainingArguments(
        train_file=str(train),
        validation_file=str(valid),
        block_size=8,
        max_train_samples=1000,
        max_eval_samples=1000,
    )
    train_ds, eval_ds, _ = _call(args, tmp_path, do_train=True, do_eval=True)
    assert len(train_ds) == 25
    assert len(eval_ds) == 10
