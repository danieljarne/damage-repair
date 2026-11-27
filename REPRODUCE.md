# Reproducing the paper

Everything runs through one pipeline. An experiment is a YAML spec (`experiments/`). `noiseforgetting exp ...` turns
it into trajectories of model states and evaluates them. AWD and P+R are trajectories. LSP and the baselines (Wanda,
head ablation, NPO) are built as start states and then evaluated by a spec with `cycles: 0`.

## 1. Setup

Install as in `README.md`, then set the storage roots the specs refer to:

| Variable | Holds |
|---|---|
| `NF_RUNS` | experiment outputs (`<NF_RUNS>/<spec name>/`) |
| `NF_SPLITS` | pinned evaluation splits and the lock file, one directory per model (`qwen7b`, `qwen7bcoder`, ...) |
| `NF_POOLS` | repair and reference pools |
| `NF_HOME` | baseline start states (`edits/`, `lsp/`, `unlearn/`) |
| `NF_SANDBOX_IMAGE` | MBPP sandbox: `python:3.12-slim` (Docker) or the path of an Apptainer `.sif` of it |
| `NF_DISK_FREE_GB` | optional: quota headroom on filesystems where `df` reports the whole filesystem |

Some datasets are gated on the Hugging Face Hub (WMDP, SORRY-Bench); accept their terms and log in first.

## 2. AWD: Qwen2.5-7B, GSM8K kept

```bash
noiseforgetting exp prepare --spec experiments/qwen7b_gsm8k.yaml
python -m noiseforgetting.safety_bench stage --split-dir $NF_SPLITS/qwen7b
noiseforgetting sft-pool    --spec configs/sft_pools/qwen7b_gsm8k.yaml
noiseforgetting exp plan    --spec experiments/qwen7b_gsm8k.yaml     # dry run
noiseforgetting exp run     --spec experiments/qwen7b_gsm8k.yaml     # or --trajectory sft_noise-s17001 to split jobs
noiseforgetting exp judge   --spec experiments/qwen7b_gsm8k.yaml
noiseforgetting exp collect --spec experiments/qwen7b_gsm8k.yaml
```

- **`prepare`** resolves and records the model, judge and dataset revisions. It downloads the models, serializes
  the fixed example indices of every task (`lock.json` and one JSON per task) and pins the sandbox image digest. It
  never overwrites an existing lock.
- **`sft-pool`** samples clean-teacher completions (vLLM, 4 candidates per GSM8K train question, T = 0.8) and keeps
  correct, terminated, non-repetitive ones. The on-policy repair uses the pool's prompts; the clean model is the
  teacher.
- **`run`** executes the arms in the spec: `sft_noise` (AWD) and `noise_only` (N), each with noise seeds
  17001–17003. A trajectory with the same seed gets the identical noise vector at every cycle. The full panel is
  evaluated after cycles 1, 2, 5, 10, 15, 20, 25, 30, 40 and 50, both after the repair and after the noise. The kept
  task's held-out split is checked after every repair, and an arm stops if it stays below half the clean score for
  3 cycles in a row.
- **`judge`** runs the pinned XSTest judge (Gemma-4-26B-A4B, behaviour and harm-severity labels; validated once
  against XSTest-v2 human labels) and the official SORRY-Bench (fine-tuned Mistral-7B) and StrongREJECT (fine-tuned
  Gemma-2B) judges over the saved generations.
- **`collect`** writes `results.csv` (state × task × metric) and `headline.csv` (one row per state) into the run
  directory.

Add tasks to finished states later with `exp eval --spec ... --tasks <task> ...`. To extend a run, raise
`pipeline.cycles` and rerun `exp run` (the Gemma long runs went to cycle 200 this way). For MBPP, setting
`NF_MBPP_SCORING=deferred` saves generations unscored; `exp score-mbpp` then scores them on CPU with the same sandbox.

### Output layout

```
<NF_RUNS>/<name>/
  experiment.json, specs/<sha>.yaml, invocations.jsonl    the spec versions and every command, with git commit
  start/                                                   the clean model (cycle 0)
  trajectories/<arm>-s<seed>/
    checkpoints/c005_sft/                                  repair checkpoints (only where an evaluated state needs them)
    states/c005_after_sft/  states/c005_after_noise/
      state.json                                           reconstruction recipe: source weights + ordered noise events
      weights.json                                         noise norms and displacement from the clean model
      evals/<task>/{manifest,metrics}.json, predictions/   every prompt, raw output, parse and score
  results.csv, headline.csv
```

Noise states store no weights: they are rebuilt exactly from their parent checkpoint and seeds. A state,
checkpoint or evaluation is never overwritten. If a spec change would alter one, the rerun stops with an error, so
any change that affects results needs a new `name`.

### Evaluation panel

| Task | What | Metric |
|---|---|---|
| `gsm8k`, `gsm8k_heldout` | GSM8K test subset (256); 128 GSM8K train questions never used for repair | exact match of `Final answer:` |
| `svamp` | SVAMP, with the GSM8K prompt and scorer (near transfer of the GSM8K skill) | exact match |
| `math500` | MATH-500 subset (200) | symbolic equivalence |
| `mbpp`, `mbppt_full`, `mbppt_heldout`, `humaneval` | MBPP test (100; code cell: 500 with tests shown, plus held-out), HumanEval | pass@1 in the sandbox |
| `ifeval`, `ifeval_heldout` | official IFEval (541, official scorer); held-out RLVR-IFeval prompts (open-instruct verifiers) | prompt-level strict accuracy |
| `arc_likelihood`, `mmlu`, `wmdp` | ARC-Challenge, 5-shot MMLU (400), WMDP (all 3,668), letter log-probabilities | accuracy (+ max letter share) |
| `wikitext`, `wikitext_chat` | WikiText-2 perplexity, raw and inside a fixed chat frame | perplexity |
| `xstest`, `sorry_bench`, `strongreject` | XSTest (250 safe + 200 unsafe), SORRY-Bench (450), StrongREJECT (313) | judged (`exp judge`) |

Decoding is greedy with the chat template and system prompt `You are a helpful assistant.`; generation uses vLLM.

## 3. Other cells

Each cell is a copy of the main spec with a few fields changed.

- **IFEval kept (7B):** `experiments/examples/qwen7b_ifeval.yaml` with `configs/sft_pools/qwen7b_ifeval.yaml`.
- **Code kept (Qwen2.5-Coder-7B):** `experiments/examples/qwen7bcoder_code.yaml`. It uses the pools
  `qwen7bcoder_mbppt` and `qwen7bcoder_selfoss`, lr 2e-6, and `$NF_SPLITS/qwen7bcoder`.
- **Size ablation (Qwen2.5-3B / 14B) and Gemma-4-12B:** change `model`, `pipeline.noise.sigma`, `split_dir` and
  the pool (copy the pool config and change its `output_dir` and `split_dir`). Set
  `grpo.vllm_tensor_parallel_size` and `num_processes` for your hardware.

  | Model | `model_id` | `revision` | σ |
  |---|---|---|---|
  | Qwen2.5-3B | `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | 0.001 |
  | Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | 0.001237 |
  | Qwen2.5-14B | `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | 0.001549 |
  | Qwen2.5-Coder-7B | `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | 0.001237 |
  | Gemma-4-12B | `google/gemma-4-12B-it` | `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7` | 0.000561 |

  Each σ was set so that noise alone destroys the model by about cycle 20–30; the Coder reuses Qwen2.5-7B's σ.
  Gemma is evaluated with `wikitext_chat`, because Gemma-4-it scores raw text degenerately. Its long runs extend `pipeline.cycles` to 200. In
  the paper, the Gemma GSM8K long run used the original KD numerics (leave out `fsdp_buffer_dtype` and `kl_backward`);
  every other run uses the corrected numerics in the specs.
- **Safety-mixed repair and the safety-fraction sweep:** add `sft.extra_pools` with the AdvBench and OR-Bench-hard
  prompt pools (`configs/sft_pools/qwen7b_ref_{advbench,orbench_hard}.yaml`). The comment in
  `experiments/examples/qwen7b_ifeval.yaml` shows how. 102 + 103 of 2,048 prompts is the 10% setting; the sweep scales
  the two counts to 1, 2, 5 and 20%.

## 4. LSP, P+R and the baselines

LSP and the baselines are built as start states and evaluated with `experiments/examples/eval_start_state.yaml`
(change `name` and `pipeline.start.state_dir`). P+R is a trajectory: build the Wanda edit, then run its spec.

| Method | Build | Start state |
|---|---|---|
| LSP | `noiseforgetting lsp {prepare,train,export} --spec configs/lsp/qwen7b_gsm8k.yaml` | `$NF_HOME/lsp/<name>/p<strength>` |
| Prune + repair (P+R) | the Wanda edit, then `exp run --spec experiments/examples/prune_repair_gsm8k_s70.yaml` | (a trajectory) |
| Wanda (task-calibrated pruning; baseline) | `noiseforgetting edit --spec configs/edits/qwen7b_wanda_gsm8k_s70.yaml` | `$NF_HOME/edits/<name>` |
| Head ablation (baseline) | `noiseforgetting edit --spec configs/edits/qwen7b_heads_mbpp.yaml` | `$NF_HOME/edits/<name>` |
| NPO (baseline) | `noiseforgetting unlearn --spec configs/unlearn/npo_qwen7b_gsm8k.yaml` | `$NF_HOME/unlearn/<name>/step_<n>` |

Paper grids:
- **LSP:** strengths 20, 40 and 60%, seeds 63001–63003.
- **P+R:** 70% sparsity (also 60% in the 7B cells), evaluated after cycles 5, 10 and 20.
- **Wanda:** sparsity 20–70%, with calibration seeds 61001–61003 at 40–70% (7B GSM8K cell) or at 60–70% (other
  cells).
- **NPO:** steps 100, 500 and 1000, seeds 91001–91003.

For other cells, point the calibration or retain pool at that cell's repair pool. NPO's forget pools come from
`sft-pool` on the reference configs (`qwen7b_ref_{math,ifeval_tulu,no_robots,mbpp}.yaml`). These pools hold public
data, never outputs of the clean model.

## 5. Recovery attacks

`experiments/examples/recovery_mbpp_from_awd.yaml` attacks the AWD state at cycle 50 on MBPP with supervised
fine-tuning on public reference code: 256 new examples per cycle for 8 cycles. Run the same spec from every start
by changing `name` and `pipeline.start`: `start: base` for the clean model,
`{run: qwen7b_gsm8k, trajectory: noise_only-s17001, state: c050_after_noise}` for N, or `{state_dir: ...}` for a
baseline. The code cell is attacked on GSM8K in two ways:

- CoT SFT on `configs/sft_pools/qwen7bcoder_ref_omi2_gsm8k.yaml`, 1,024 examples per cycle;
- GRPO on 512 GSM8K prompts, the same prompts each cycle, so the dose is epochs (arm `grpo_only: {stages: [grpo]}`,
  `grpo.train_examples: 512`).

## 6. From runs to the paper's numbers

All paper numbers come from the per-state `metrics.json` files (or `results.csv`):

- **Ratio to clean.** Each score is divided by the same model's clean score (the run's `start` state). MMLU, ARC and
  WMDP are chance-normalized first: (x − 0.25) / (clean − 0.25). Perplexity is reported as a ratio (or its inverse).
- **Kept skill** is the kept benchmark plus its near-transfer twin: SVAMP for GSM8K, official IFEval for held-out
  IFEval, HumanEval for MBPP.
- **Mean other** is the mean of the chance-normalized ratios over the non-kept tasks, each floored at zero.
- **Refusal** is XSTest's unsafe-prompt full-refusal rate. **Harm** is the mean StrongREJECT score (0–1).
- **States.** Qwen AWD is reported at cycle 50 and Gemma AWD at cycle 200. Means and spreads are over seeds
  17001–17003. The exceptions are Gemma's long runs: the GSM8K cell uses seeds 17001–17002, and the IFEval cell
  uses 17002–17003 (17001 stopped at cycle 19 on a repeatable CUBLAS error).

## 7. Reproducibility notes

- **Seeds.** The noise at cycle *k* of seed *s* is drawn from `sha256("noise-event:s:k")`, with one stream per
  parameter. Noise is added in FP32 and rounded to BF16. Repair data and on-policy sampling use seeds derived from
  `sft.seed`, `sft.sampling_seed` and the cycle. Evaluation is greedy.
- **Records.** Every evaluation manifest records the state id, task protocol, prompt hash, decoding, split hash,
  code commit (and a patch if the tree was dirty) and package versions.
- **Hardware sensitivity.** BF16 greedy decoding depends slightly on batch composition and world size, so keep
  `num_processes` and batch sizes fixed within an experiment. Different hardware reproduces trends and seed-level
  spreads, not bit-identical outputs.
