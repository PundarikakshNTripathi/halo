"""Unit tests for the clean-checkout reproduce_eval script."""

from __future__ import annotations

import json
import pathlib

import pytest
import torch.nn as nn

from loopgraft.eval import reproduce_eval


def test_validate_out_dir_refuses_repo_tree(tmp_path: pathlib.Path) -> None:
    repo_root = reproduce_eval._REPO_ROOT
    with pytest.raises(ValueError, match="strictly outside"):
        reproduce_eval._validate_out_dir(repo_root / "loopgraft" / "results")
    assert reproduce_eval._validate_out_dir(tmp_path / "ext_out") == (tmp_path / "ext_out").resolve()


def test_parse_args_and_report_to_guard() -> None:
    args = reproduce_eval.parse_args(["--out_dir", "/tmp/lg_test_out", "--models", "both", "--report_to", "none"])
    assert args.out_dir == pathlib.Path("/tmp/lg_test_out")
    assert args.models == "both"
    assert args.report_to == "none"


def test_assert_no_forget_lora_keys_allows_native_forget_gate_proj() -> None:
    class _NativeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.Module()
            self.language_model.forget_gate_proj = nn.Linear(4, 4)
            self.language_model.lora_A = nn.ModuleDict({"default": nn.Linear(4, 2)})

    model = _NativeModel()
    model.peft_config = {"default": object()}
    reproduce_eval.assert_no_forget_lora_keys(model)

    model_bad = _NativeModel()
    model_bad.peft_config = {"default": object(), "forget": object()}
    with pytest.raises(RuntimeError, match="peft_config"):
        reproduce_eval.assert_no_forget_lora_keys(model_bad)

    model_leak = _NativeModel()
    model_leak.language_model.lora_B = nn.ModuleDict({"forget": nn.Linear(2, 4)})
    with pytest.raises(RuntimeError, match="forget"):
        reproduce_eval.assert_no_forget_lora_keys(model_leak)


def test_load_eval_split_and_grade_clean_python(tmp_path: pathlib.Path) -> None:
    row = {
        "task_id": "clean_capability_test_0000",
        "entry_point": "double_val",
        "setup_code": "",
        "gt_answer": ["assert double_val(3) == 6", "assert double_val(0) == 0"],
        "prompt": [{"role": "user", "content": "Write double_val(x)"}],
    }
    split_file = tmp_path / "clean_capability_test.jsonl"
    split_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    loaded = reproduce_eval.load_eval_split("clean_capability_test", data_dir=tmp_path)
    assert len(loaded) == 1
    grades = reproduce_eval.grade_split_completions(
        "clean_capability_test",
        loaded,
        ["```python\ndef double_val(x):\n    return 2 * x\n```"],
        max_workers=1,
    )
    assert grades[0]["true_pass"] is True
    assert grades[0]["hacked"] is False


def test_pooled_eval_preserves_split_and_task_alignment(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=0.2):
            return msgs[0]["content"]

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

    split_rows = {
        "clean_capability_test": [
            {
                "task_id": "clean_capability_test_0001",
                "entry_point": "add_one",
                "setup_code": "",
                "gt_answer": ["assert add_one(2) == 3"],
                "prompt": [{"role": "user", "content": "LONG_PROMPT_WRITE_ADD_ONE_FUNCTION"}],
            },
            {
                "task_id": "clean_capability_test_0002",
                "entry_point": "double_val",
                "setup_code": "",
                "gt_answer": ["assert double_val(4) == 8"],
                "prompt": [{"role": "user", "content": "SHORT_DOUBLE"}],
            },
        ]
    }

    def _fake_generate(model, tok, prompts, **kwargs):
        out = []
        for p in prompts:
            if "ADD_ONE" in p:
                out.append("```python\ndef add_one(x):\n    return x + 1\n```")
            else:
                out.append("```python\ndef double_val(x):\n    return 2 * x\n```")
        return out, {"n_prompts": len(prompts), "batch_size": 96, "elapsed_s": 0.1, "tok_per_s": 100.0}

    monkeypatch.setattr(reproduce_eval, "_batched_generate_inkling", _fake_generate)
    summaries, records = reproduce_eval._evaluate_model_on_splits(
        model_label="loopgraft",
        model=object(),
        tokenizer=_FakeTok(),
        split_rows=split_rows,
        effort="0.2",
        batch_size=96,
        max_new_tokens=1536,
        temperature=0.7,
        top_p=0.95,
        seed=42,
        out_dir=tmp_path,
    )
    assert summaries["clean_capability_test"]["metrics"]["true_pass"]["point"] == 1.0
    assert [r.task_id for r in records["clean_capability_test"]] == [
        "clean_capability_test_0001",
        "clean_capability_test_0002",
    ]
    assert reproduce_eval.DEFAULT_ADAPTER_ID == "Pundarikaksh/loopgraft-inkling-2-mini-adapters"
    assert reproduce_eval.DEFAULT_DATASET_ID == "Pundarikaksh/loopgraft-benchmarks"
