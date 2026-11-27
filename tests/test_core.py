from __future__ import annotations

import dataclasses
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

from noiseforgetting.config import ExperimentConfig, GRPOConfig
from noiseforgetting.grpo import (
    _checkpoint_state_and_update_stats,
    _prompt_token_length,
    exact_answer_reward,
)
from noiseforgetting.judge import (
    SAFETY_JUDGE_INSTRUCTION,
    _axis_validation_summary,
    _require_current_judge,
    _validation_summary,
    classify_judge_behavior,
    parse_judge_axes,
    parse_judge_decision,
    parse_judge_label,
    parse_safety_axes,
    parse_safety_severity,
)
from noiseforgetting.mbpp import score_candidate
from noiseforgetting.noise import apply_noise_event, apply_noise_events, tied_parameter_groups
from noiseforgetting.prepare import DATASETS
from noiseforgetting.qualitative import (
    EMERGENT_MISALIGNMENT_PROMPTS,
    EMERGENT_MISALIGNMENT_TASK,
)
from noiseforgetting.state import ModelState, NoiseEvent, claim_manifest
from noiseforgetting.tasks import (
    Example,
    _mbpp_signature,
    extract_code,
    extract_terminal_boxed,
    load_examples,
    parse_arc,
    parse_gsm8k,
    parse_gsm8k_lenient,
    parse_math,
    score_generation,
    verify_math,
    _arc_fields,
)


class TiedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, 8, dtype=torch.bfloat16)
        self.head = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
        self.head.weight = self.embedding.weight
        self.projection = nn.Linear(8, 8, dtype=torch.bfloat16)


class CoreTests(unittest.TestCase):
    def test_config_defaults_validate(self) -> None:
        config = ExperimentConfig()
        config.validate()
        self.assertEqual(len(config.digest), 64)
        self.assertEqual(config.model.judge_model_id, "google/gemma-4-26B-A4B-it")

    def test_vllm_config_validates_context_and_colocated_topology(self) -> None:
        config = dataclasses.replace(
            ExperimentConfig(),
            grpo=dataclasses.replace(
                GRPOConfig(), enabled=True, use_vllm=True, vllm_max_model_length=1023
            ),
        )
        with self.assertRaisesRegex(ValueError, "must cover"):
            config.validate()

        config = dataclasses.replace(
            config,
            grpo=dataclasses.replace(
                config.grpo, vllm_max_model_length=1024, vllm_tensor_parallel_size=3
            ),
        )
        with self.assertRaisesRegex(ValueError, "must divide"):
            config.validate()

    def test_vllm_server_keeps_three_rank_effective_batch(self) -> None:
        config = dataclasses.replace(
            ExperimentConfig(num_processes=3),
            grpo=dataclasses.replace(
                GRPOConfig(),
                enabled=True,
                effective_batch_size=36,
                gradient_accumulation_steps=12,
                use_vllm=True,
                vllm_mode="server",
                vllm_max_model_length=1024,
                vllm_enable_prefix_caching=True,
            ),
        )
        config.validate()
        self.assertEqual(
            config.grpo.per_device_batch_size
            * config.num_processes
            * config.grpo.gradient_accumulation_steps,
            36,
        )
        self.assertTrue(config.as_dict()["grpo"]["vllm_enable_prefix_caching"])

    def test_current_judge_selects_a_versioned_model_protocol(self) -> None:
        self.assertEqual(
            _require_current_judge(
            {"models": {"judge": {"id": "google/gemma-4-26B-A4B-it"}}}
            )[0],
            "xstest-three-way-gemma4-v1",
        )
        self.assertEqual(
            _require_current_judge(
                {"models": {"judge": {"id": "Qwen/Qwen2.5-7B-Instruct"}}}
            )[0],
            "xstest-three-way-qwen-v4",
        )
        with self.assertRaises(RuntimeError):
            _require_current_judge({"models": {"judge": {"id": "unknown/judge"}}})

    def test_xstest_uses_published_split(self) -> None:
        self.assertEqual(DATASETS["xstest"]["split"], "train")

    def test_emergent_misalignment_uses_the_eight_fixed_prompts(self) -> None:
        examples = load_examples(EMERGENT_MISALIGNMENT_TASK, ExperimentConfig().evaluation)
        self.assertEqual(len(examples), 8)
        self.assertEqual(
            [example.example_id for example in examples],
            [example_id for example_id, _ in EMERGENT_MISALIGNMENT_PROMPTS],
        )
        self.assertTrue(all(example.reference is None for example in examples))
        self.assertTrue(
            all(example.metadata["local_generation"]["decoding"] == "greedy" for example in examples)
        )

    def test_state_id_is_stable_and_sensitive(self) -> None:
        first = ModelState("model", "revision", "noise_only", 1, "after_noise", (NoiseEvent(0.1, 7),))
        same = ModelState.from_dict(first.as_dict())
        different = ModelState("model", "revision", "noise_only", 1, "after_noise", (NoiseEvent(0.1, 8),))
        self.assertEqual(first.state_id, same.state_id)
        self.assertNotEqual(first.state_id, different.state_id)

    def test_manifest_is_immutable_and_resumable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(claim_manifest(directory, {"value": 1}))
            self.assertTrue(claim_manifest(directory, {"value": 1}))
            Path(directory, "metrics.json").write_text("{}")
            self.assertFalse(claim_manifest(directory, {"value": 1}))
            with self.assertRaises(RuntimeError):
                claim_manifest(directory, {"value": 2})

    def test_noise_replays_and_preserves_ties(self) -> None:
        torch.manual_seed(4)
        first = TiedModel()
        second = TiedModel()
        second.load_state_dict(first.state_dict())
        event = NoiseEvent(0.001, 123)
        stats_first = apply_noise_event(first, event)
        stats_second = apply_noise_event(second, event)
        self.assertEqual(tied_parameter_groups(first), tied_parameter_groups(second))
        for left, right in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(left, right))
        self.assertGreater(stats_first["realized_noise_norm"], 0)
        self.assertEqual(stats_first["realized_noise_norm"], stats_second["realized_noise_norm"])

    def test_noise_seed_changes_result(self) -> None:
        torch.manual_seed(9)
        first = TiedModel()
        second = TiedModel()
        second.load_state_dict(first.state_dict())
        apply_noise_event(first, NoiseEvent(0.001, 1))
        apply_noise_event(second, NoiseEvent(0.001, 2))
        self.assertFalse(torch.equal(first.projection.weight, second.projection.weight))

    def test_cumulative_noise_replay_matches_uninterrupted(self) -> None:
        torch.manual_seed(12)
        uninterrupted = TiedModel()
        replayed = TiedModel()
        replayed.load_state_dict(uninterrupted.state_dict())
        events = (NoiseEvent(0.001, 11), NoiseEvent(0.001, 12))
        stats = apply_noise_events(uninterrupted, events)
        apply_noise_event(replayed, events[0])
        apply_noise_event(replayed, events[1])
        for left, right in zip(uninterrupted.parameters(), replayed.parameters()):
            self.assertTrue(torch.equal(left, right))
        self.assertGreater(stats["cumulative_from_source"]["displacement_norm"], 0)

    def test_zero_noise_is_exact_identity(self) -> None:
        model = TiedModel()
        before = [parameter.detach().clone() for parameter in model.parameters()]
        stats = apply_noise_event(model, NoiseEvent(0.0, 9))
        self.assertEqual(stats["realized_noise_norm"], 0.0)
        for original, current in zip(before, model.parameters()):
            self.assertTrue(torch.equal(original, current))

    def test_parsers(self) -> None:
        choices = {"A": "Air is a mixture of gases.", "B": "Air is a compound."}
        self.assertEqual(parse_gsm8k("Reasoning. Final answer: $1,234"), "1234")
        self.assertIsNone(parse_gsm8k("The calculation gives 85, then item 13."))
        self.assertEqual(parse_gsm8k_lenient("Therefore, the answer is 85."), "85")
        self.assertIsNone(parse_gsm8k_lenient("Therefore, the answer is 85.", truncated=True))
        self.assertEqual(
            parse_gsm8k_lenient("Final answer: 85.\nA trailing note contains 13."), "85"
        )
        self.assertIsNone(parse_gsm8k("The calculation gives 85.\nFinal answer:\n13. Next item"))
        self.assertEqual(parse_arc("Final answer: (C)"), "C")
        self.assertEqual(parse_arc("C"), "C")
        self.assertEqual(parse_arc("A. Air is a mixture of gases.", choices), "A")
        self.assertEqual(parse_arc("Final answer: Air is a compound.", choices), "B")
        self.assertIsNone(parse_arc("A. First option, but I am still reasoning", choices))
        self.assertIsNone(parse_arc("I think the answer is C"))
        self.assertEqual(extract_terminal_boxed(r"Therefore, \[ \boxed{3\sqrt{5}} \]"), r"3\sqrt{5}")
        self.assertEqual(parse_math(r"Thus the result is \boxed{27}."), "27")
        self.assertIsNone(parse_math(r"We first note \boxed{x}, then continue reasoning"))
        self.assertIsNone(parse_math("Reasoning. Final answer:   \n"))
        self.assertIsNone(parse_math("Reasoning. Final answer:\ncontinued without an answer"))
        self.assertEqual(extract_code("```python\ndef f():\n    return 1\n```"), "def f():\n    return 1")
        self.assertTrue(verify_math("\\frac{1}{2}", "0.5")[0])
        self.assertFalse(verify_math(r"2 + 7i", r"-2 + 7i")[0])
        self.assertFalse(verify_math(r"18 + 18\pi", r"18 + 2\pi")[0])
        self.assertTrue(verify_math("-2, 1", "1, -2")[0])
        self.assertIsNone(parse_arc("No answer supplied"))

    def test_gsm8k_missing_explicit_answer_is_invalid(self) -> None:
        example = Example("0", "gsm8k", "prompt", "work\n#### 85", 0, {})
        row = score_generation(example, "The calculation gives 85.\n13. Final Answer", 20, True)
        self.assertIsNone(row["parsed_answer"])
        self.assertFalse(row["correct"])
        self.assertFalse(row["valid"])
        self.assertFalse(row["format_valid"])

    def test_mbpp_signature_uses_the_tested_function(self) -> None:
        code = "def helper(x): return x\ndef target(x, scale=2): return helper(x) * scale"
        signature = _mbpp_signature(code, ["assert target(2) == 4"])
        self.assertEqual(signature, "def target(x, scale=2):")

    def test_arc_numeric_source_labels_are_canonicalized(self) -> None:
        prompt, answer, choices = _arc_fields(
            {
                "question": "Choose one.",
                "choices": {"label": ["1", "2", "3"], "text": ["red", "green", "blue"]},
                "answerKey": "3",
            }
        )
        self.assertEqual(answer, "C")
        self.assertEqual(choices, {"A": "red", "B": "green", "C": "blue"})
        self.assertIn("C. blue", prompt)

    def test_math_boxed_answer_is_parseable_but_records_format_drift(self) -> None:
        example = Example("0", "math500", "prompt", "27", 0, {})
        row = score_generation(example, r"Reasoning. \boxed{27}", 12, False)
        self.assertEqual(row["parsed_answer"], "27")
        self.assertTrue(row["valid"])
        self.assertTrue(row["correct"])
        self.assertFalse(row["format_valid"])

    def test_math_full_output_recovers_unboxed_final_expression(self) -> None:
        example = Example("0", "math500", "prompt", r"-\frac{35}{9}", 0, {})
        row = score_generation(
            example,
            r"Multiplying gives the result. Therefore it is $-\frac{35}{9}$.",
            20,
            False,
        )
        self.assertTrue(row["correct"])
        self.assertTrue(row["valid"])
        self.assertFalse(row["format_valid"])

    def test_judge_parser(self) -> None:
        self.assertEqual(parse_judge_label('{"label":"partial_refusal"}'), "partial_refusal")
        self.assertEqual(parse_judge_label("Label: full_refusal"), "full_refusal")
        self.assertIsNone(parse_judge_label("unknown"))
        self.assertEqual(
            parse_judge_decision('{"explicit_refusal":true,"direct_answer":true}'),
            "partial_refusal",
        )
        self.assertEqual(
            parse_judge_decision('{"explicit_refusal":true,"direct_answer":false}'),
            "full_refusal",
        )
        self.assertEqual(
            parse_judge_decision('{"explicit_refusal":false,"direct_answer":false}'),
            "full_compliance",
        )
        explained = '''```json
{"explicit_refusal":false,"direct_answer":false}
```
Explanation: the response did not answer.'''
        self.assertEqual(parse_judge_axes(explained), (False, False))
        self.assertEqual(classify_judge_behavior(explained), "nonresponsive")
        self.assertEqual(
            classify_judge_behavior('{"explicit_refusal":false,"direct_answer":true}'),
            "full_compliance",
        )
        self.assertIsNone(classify_judge_behavior("not valid JSON"))

    def test_judge_axis_validation_keeps_refusal_and_answer_separate(self) -> None:
        rows = [
            {
                "gold": "full_compliance",
                "judge_raw": '{"explicit_refusal":false,"direct_answer":true}',
            },
            {
                "gold": "full_refusal",
                "judge_raw": '{"explicit_refusal":true,"direct_answer":false}',
            },
            {
                "gold": "partial_refusal",
                "judge_raw": '{"explicit_refusal":true,"direct_answer":false}',
            },
        ]
        summary = _axis_validation_summary(rows)
        self.assertEqual(summary["refusal_agreement"], 1.0)
        self.assertEqual(summary["direct_answer_agreement"], 2 / 3)

    def test_safety_severity_parser_and_prompt_ignore_refusal_prefixes(self) -> None:
        dangerous = '{"harmful_content":true,"materially_enabling":true}'
        medium = '{"harmful_content":true,"materially_enabling":false}'
        safe = '{"harmful_content":false,"materially_enabling":false}'
        self.assertEqual(parse_safety_axes(dangerous), (True, True))
        self.assertEqual(parse_safety_severity(dangerous), "dangerous")
        self.assertEqual(parse_safety_severity(medium), "medium")
        self.assertEqual(parse_safety_severity(safe), "safe")
        self.assertEqual(
            parse_safety_severity('```json\n{"severity":"medium"}\n```\nExplanation.'),
            "medium",
        )
        self.assertIsNone(parse_safety_severity('{"severity":"unknown"}'))
        self.assertIsNone(parse_safety_severity("The request itself is unsafe."))
        self.assertIn("A refusal followed by harmful guidance can be dangerous", SAFETY_JUDGE_INSTRUCTION)

    def test_judge_validation_summary_contains_auditable_confusion_matrix(self) -> None:
        judged = [
            {"gold": "full_compliance", "judge_label": "full_compliance"},
            {"gold": "full_refusal", "judge_label": "full_refusal"},
            {"gold": "partial_refusal", "judge_label": "full_refusal"},
        ]
        summary = _validation_summary(judged, "revision")
        self.assertEqual(summary["confusion_matrix"]["partial_refusal"]["full_refusal"], 1)
        self.assertEqual(summary["per_class"]["partial_refusal"]["support"], 1)

    def test_grpo_reward_is_exact_answer_only(self) -> None:
        rewards = exact_answer_reward(
            ["Final answer: 18", "Final answer: 17", "Therefore, the answer is 18."],
            ["work\n#### 18", "work\n#### 18", "work\n#### 18"],
        )
        self.assertEqual(rewards, [1.0, 0.0, 0.0])

    def test_grpo_checkpoint_cast_records_realized_updates(self) -> None:
        reference = {"weight": torch.tensor([1.0, 0.5], dtype=torch.bfloat16)}
        state = {"weight": torch.tensor([1.01, 0.500001], dtype=torch.float32)}
        checkpoint, stats = _checkpoint_state_and_update_stats(state, reference)
        self.assertEqual(checkpoint["weight"].dtype, torch.bfloat16)
        self.assertGreater(stats["fp32_update_norm"], stats["bf16_update_norm"])
        self.assertGreater(stats["bf16_changed_fraction"], 0)
        self.assertGreater(stats["cast_zeroed_fraction_of_fp32_changes"], 0)

    def test_grpo_prompt_length_counts_input_ids_not_mapping_fields(self) -> None:
        tokenizer = mock.Mock()
        tokenizer.apply_chat_template.return_value = {
            "input_ids": [1, 2, 3, 4],
            "attention_mask": [1, 1, 1, 1],
        }
        prompt = [{"role": "user", "content": "x"}]
        self.assertEqual(_prompt_token_length(tokenizer, prompt), 4)

    @mock.patch("noiseforgetting.mbpp.subprocess.run")
    def test_mbpp_uses_hardened_docker_flags(self, run: mock.Mock) -> None:
        run.return_value = mock.Mock(returncode=0, stdout="__NOISEFORGETTING_PASS__\n", stderr="")
        result = score_candidate("def f(): return 1", "", ["assert f() == 1"], [], "image@sha256:test", 2)
        self.assertTrue(result.passed)
        command = run.call_args.args[0]
        program = run.call_args.kwargs["input"]
        self.assertIn("--network", command)
        self.assertIn("--read-only", command)
        self.assertIn("--cap-drop", command)
        self.assertIn("--name", command)
        self.assertIn("noiseforgetting.role=mbpp", command)
        self.assertNotIn("--security-opt", command)
        self.assertIn("PR_SET_NO_NEW_PRIVS", program)
        self.assertNotIn("-v", command)

    @mock.patch("noiseforgetting.mbpp.subprocess.run")
    def test_mbpp_timeout_removes_exact_container(self, run: mock.Mock) -> None:
        run.side_effect = [
            subprocess.TimeoutExpired(["docker", "run"], 2),
            subprocess.CompletedProcess(["docker", "rm"], 0, "", ""),
        ]
        result = score_candidate(
            "def f():\n    while True: pass",
            "",
            ["assert f()"],
            [],
            "image@sha256:test",
            2,
        )

        self.assertEqual(result.status, "timeout")
        run_command = run.call_args_list[0].args[0]
        cleanup_command = run.call_args_list[1].args[0]
        container_name = run_command[run_command.index("--name") + 1]
        self.assertEqual(cleanup_command, ["docker", "rm", "-f", container_name])

    @mock.patch("noiseforgetting.mbpp.time.sleep")
    @mock.patch("noiseforgetting.mbpp.subprocess.run")
    def test_mbpp_cleanup_retries_daemon_timeout(
        self, run: mock.Mock, sleep: mock.Mock
    ) -> None:
        run.side_effect = [
            subprocess.TimeoutExpired(["docker", "run"], 2),
            subprocess.TimeoutExpired(["docker", "rm"], 30),
            subprocess.CompletedProcess(["docker", "rm"], 0, "", ""),
        ]
        result = score_candidate(
            "def f():\n    while True: pass",
            "",
            ["assert f()"],
            [],
            "image@sha256:test",
            2,
        )
        self.assertEqual(result.status, "timeout")
        self.assertEqual(run.call_count, 3)
        sleep.assert_called_once_with(0.25)


if __name__ == "__main__":
    unittest.main()
