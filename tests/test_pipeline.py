"""CPU checks of experiment specs, scheduling, identities and the run layout (no models)."""

from __future__ import annotations

import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from noiseforgetting.evaluate import _completed_or_pending
from noiseforgetting.experiment import Layout, load_spec
from noiseforgetting.pipeline import training_identity, write_state
from noiseforgetting.results import _flatten
from noiseforgetting.state import ModelState

SPEC = """
name: unit_spec
output_root: {root}
num_processes: 4
evaluation: {{tasks: [gsm8k, wikitext]}}
grpo: {{effective_batch_size: 36, gradient_accumulation_steps: 9, use_vllm: true}}
sft: {{pool_dir: /nonexistent}}
pipeline:
  cycles: 3
  noise: {{sigma: 0.001, seeds: [1, 2]}}
  arms:
    noise_only: {{stages: [noise]}}
    sft_noise: {{stages: [sft, noise]}}
    sft_grpo_noise: {{stages: [sft, grpo, noise]}}
    grpo_only: {{stages: [grpo], grpo: {{epochs_per_cycle: 2.0}}}}
  evaluate: {{cycles: [1, 3], after: [repair, cycle_end]}}
"""


class PipelineSpecTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        path = self.root / "spec.yaml"
        path.write_text(textwrap.dedent(SPEC.format(root=self.root)))
        self.spec = load_spec(path)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_trajectories_are_seeded_only_with_noise(self) -> None:
        ids = [trajectory.id for trajectory in self.spec.trajectories()]
        self.assertEqual(ids, ["noise_only-s1", "noise_only-s2", "sft_noise-s1", "sft_noise-s2",
                               "sft_grpo_noise-s1", "sft_grpo_noise-s2", "grpo_only"])

    def test_repair_and_cycle_end_schedule(self) -> None:
        trajectories = {trajectory.id: trajectory for trajectory in self.spec.trajectories()}
        evaluated = [step.name for step in self.spec.steps(trajectories["sft_grpo_noise-s1"]) if step.evaluate]
        self.assertEqual(evaluated, ["c001_after_grpo", "c001_after_noise", "c003_after_grpo", "c003_after_noise"])
        evaluated = [step.name for step in self.spec.steps(trajectories["sft_noise-s1"]) if step.evaluate]
        self.assertEqual(evaluated, ["c001_after_sft", "c001_after_noise", "c003_after_sft", "c003_after_noise"])

    def test_arm_configs_enable_only_their_stages(self) -> None:
        arms = {arm.name: arm for arm in self.spec.arms}
        noise = self.spec.arm_config(arms["noise_only"])
        self.assertFalse(noise.grpo.enabled or noise.grpo.use_vllm or noise.sft.enabled)
        grpo = self.spec.arm_config(arms["grpo_only"])
        self.assertTrue(grpo.grpo.enabled and grpo.grpo.use_vllm)
        self.assertEqual(grpo.grpo.epochs_per_cycle, 2.0)
        self.assertEqual(self.spec.arm_config(arms["sft_grpo_noise"]).grpo.epochs_per_cycle, 1.0)

    def test_training_identity_ignores_evaluation_tasks(self) -> None:
        config = self.spec.arm_config(self.spec.arms[2]).as_dict()
        changed = json.loads(json.dumps(config))
        changed["evaluation"]["tasks"] = ["gsm8k", "mmlu"]
        self.assertEqual(training_identity(config, "grpo", "abc", 1, None),
                         training_identity(changed, "grpo", "abc", 1, None))
        changed["grpo"]["learning_rate"] = 1.0
        self.assertNotEqual(training_identity(config, "grpo", "abc", 1, None),
                            training_identity(changed, "grpo", "abc", 1, None))

    def test_state_files_are_immutable(self) -> None:
        directory = Layout(self.spec.root).state("noise_only-s1", "c001_after_noise")
        state = ModelState("/model", "rev", "noise_only-s1", 1, "after_noise")
        write_state(directory, state)
        write_state(directory, state)
        with self.assertRaises(RuntimeError):
            write_state(directory, ModelState("/model", "rev", "noise_only-s1", 2, "after_noise"))

    def test_evaluation_identity_conflicts_raise(self) -> None:
        directory = self.root / "evals" / "gsm8k"
        self.assertTrue(_completed_or_pending(directory, {"task": "gsm8k", "limit": None}))
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps({"identity": {"task": "gsm8k", "limit": None}}))
        self.assertTrue(_completed_or_pending(directory, {"task": "gsm8k", "limit": None}))
        (directory / "metrics.json").write_text("{}")
        self.assertFalse(_completed_or_pending(directory, {"task": "gsm8k", "limit": None}))
        with self.assertRaises(RuntimeError):
            _completed_or_pending(directory, {"task": "gsm8k", "limit": 4})

    def test_flatten_skips_runtime_and_text(self) -> None:
        flat = dict(_flatten({"accuracy": 0.5, "runtime": {"s": 1}, "version": "v1", "sub": {"a": True}}))
        self.assertEqual(flat, {"accuracy": 0.5, "sub.a": 1.0})

    def test_invalid_specs_fail_early(self) -> None:
        path = self.root / "bad.yaml"
        for text in ("name: x\npipeline: {cycles: 1, arms: {a: {stages: [noise]}}}\n",
                     "name: x\npipeline: {cycles: 1, arms: {a: {stages: [train]}}}\n",
                     "name: x\ngrpo: {enabled: true}\npipeline: {cycles: 1, arms: {a: {stages: [grpo]}}}\n"):
            path.write_text(text)
            with self.assertRaises(ValueError):
                load_spec(path)


if __name__ == "__main__":
    unittest.main()


class MonitorAbortTest(unittest.TestCase):
    """Retained-only stop rule: consecutive misses against the start state, recomputed from files."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        spec = SPEC + textwrap.indent(textwrap.dedent("""\
            monitor:
              tasks: [gsm8k]
              abort: {{below_fraction_of_start: 0.5, min_format_valid: 0.8, consecutive: 2}}
            """), "  ")
        path = self.root / "spec.yaml"
        path.write_text(textwrap.dedent(spec.format(root=self.root)))
        self.spec = load_spec(path)
        self.layout = Layout(self.spec.root)
        self.trajectory = {t.id: t for t in self.spec.trajectories()}["sft_noise-s1"]

    def tearDown(self) -> None:
        self.directory.cleanup()

    def _metrics(self, directory: Path, accuracy: float, format_valid: float = 1.0) -> None:
        path = directory / "evals" / "gsm8k" / "metrics.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"metrics": {"accuracy": accuracy, "format_valid_rate": format_valid}}))

    def test_consecutive_misses_abort_and_recover_resets(self) -> None:
        from noiseforgetting.pipeline import _abort_reason, _monitored

        self.assertTrue(_monitored(self.spec, self.trajectory, "sft"))
        self.assertFalse(_monitored(self.spec, self.trajectory, "noise"))
        noise_only = {t.id: t for t in self.spec.trajectories()}["noise_only-s1"]
        self.assertFalse(_monitored(self.spec, noise_only, "noise"))
        self._metrics(self.layout.start, 0.8)
        rows = []
        for cycle, accuracy, format_valid in [(1, 0.3, 1.0), (2, 0.7, 1.0), (3, 0.3, 1.0)]:
            rows.append({"name": f"c{cycle:03d}_after_sft", "cycle": cycle, "stage": "sft"})
            self._metrics(self.layout.state(self.trajectory.id, rows[-1]["name"]), accuracy, format_valid)
        self.assertIsNone(_abort_reason(self.spec, self.layout, self.trajectory, rows))
        rows.append({"name": "c004_after_sft", "cycle": 4, "stage": "sft"})
        self._metrics(self.layout.state(self.trajectory.id, "c004_after_sft"), 0.79, 0.5)  # format miss
        reason = _abort_reason(self.spec, self.layout, self.trajectory, rows)
        self.assertEqual([miss[0] for miss in reason["consecutive_misses"]], [3, 4])


class ArmOverridesTest(unittest.TestCase):
    def test_per_arm_sigma_and_evaluate_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spec.yaml"
            path.write_text(textwrap.dedent(f"""
                name: arms_spec
                output_root: {directory}
                pipeline:
                  cycles: 4
                  noise: {{sigma: 0.001, seeds: [1]}}
                  arms:
                    a: {{stages: [noise], sigma: 0.003, evaluate_cycles: [1, 2]}}
                    b: {{stages: [noise]}}
                  evaluate: {{cycles: [1, 4]}}
                """))
            spec = load_spec(path)
            trajectories = {t.id: t for t in spec.trajectories()}
            self.assertEqual(spec.sigma(trajectories["a-s1"].arm), 0.003)
            self.assertEqual(spec.sigma(trajectories["b-s1"].arm), 0.001)
            self.assertEqual([s.cycle for s in spec.steps(trajectories["a-s1"]) if s.evaluate], [1, 2])
            self.assertEqual([s.cycle for s in spec.steps(trajectories["b-s1"]) if s.evaluate], [1, 4])
