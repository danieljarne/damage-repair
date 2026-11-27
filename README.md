# noiseforgetting

Code for the paper's experiments on **narrowing** a language model: keeping one skill while removing the rest. It
implements the three narrowing methods compared in the paper, the baselines, the recovery attacks and a shared
evaluation panel. The panel tracks the kept task and everything else: maths, code, instruction following,
knowledge, language modelling and safety.

**Narrowing methods**

- **AWD (noise + repair).** Alternate isotropic Gaussian noise on all weights with a short repair of the kept skill.
  Each cycle *k* does

  ```
  θ_{k+½} = Repair_R(θ_k)            # on-policy KD to the clean model on the kept task's prompts only
  θ_{k+1} = θ_{k+½} + σ ξ_k,  ξ_k ~ N(0, I)
  ```

  The repair samples 2,048 completions from the current model for prompts of the kept task. It then trains forward
  KL(clean ‖ model) for 64 steps with a fresh AdamW. Each cycle draws a fresh noise vector, seeded by (seed, cycle),
  so the noise-only control (N) gets exactly the same draws.
- **LSP (learnable subspace projections, Bini et al. 2026).** Project learned subspaces out of the inputs or outputs
  of every attention and MLP linear map. The subspaces are chosen by whitened SVD and trained by KL to the clean
  model on the kept task.
- **P+R (prune + repair).** Wanda pruning calibrated on the kept task, followed by the same repair as AWD without
  noise. The pruning mask is re-imposed after every cycle.

**Baselines:** Wanda pruning alone (Sun et al. 2024), attention-head ablation (Bair et al. 2026) and NPO unlearning
with an oracle forget set (Zhang et al. 2024).

## Repository

```
src/noiseforgetting/   the package: pipeline, noise, repair, evaluation, safety judges, LSP, Wanda / head
                       ablation, NPO, recovery-attack data
experiments/           qwen7b_gsm8k.yaml: AWD and N on Qwen2.5-7B with GSM8K kept
experiments/examples/  one example per other cell, P+R, evaluation of LSP / baseline states, recovery attack
configs/               repair and reference pools, LSP / Wanda / head-ablation / NPO configs, the FSDP launch config
tests/                 CPU unit tests (pytest)
REPRODUCE.md           how to run everything in the paper
```

## Install

Python 3.12 on Linux with NVIDIA GPUs. The paper ran on nodes of 4 × GH200 (H100, 96 GB). A 7B run needs 4 GPUs with
at least 80 GB each: full-parameter FSDP training with an FP32 master copy and a resident BF16 teacher.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # the paper's exact versions (see the file for CUDA 12 builds)
pip install -e . --no-deps
pytest                                 # CPU-only unit tests
```

MBPP and HumanEval run generated code in a sandbox: Docker with `python:3.12-slim`, or an Apptainer image of it
(`apptainer pull python_3.12-slim.sif docker://python:3.12-slim`) where no Docker daemon is available.

## Quick start: AWD on Qwen2.5-7B (GSM8K kept)

```bash
export NF_RUNS=$PWD/runs NF_SPLITS=$PWD/splits NF_POOLS=$PWD/pools NF_HOME=$PWD/work
export NF_SANDBOX_IMAGE=python:3.12-slim          # or /path/to/python_3.12-slim.sif

noiseforgetting exp prepare --spec experiments/qwen7b_gsm8k.yaml       # pin model, data, splits, sandbox
python -m noiseforgetting.safety_bench stage --split-dir $NF_SPLITS/qwen7b   # SORRY-Bench, StrongREJECT + judges
noiseforgetting sft-pool    --spec configs/sft_pools/qwen7b_gsm8k.yaml  # clean-teacher repair prompts
noiseforgetting exp run     --spec experiments/qwen7b_gsm8k.yaml       # AWD and noise only, 3 seeds, 50 cycles
noiseforgetting exp judge   --spec experiments/qwen7b_gsm8k.yaml       # XSTest, SORRY-Bench, StrongREJECT judges
noiseforgetting exp collect --spec experiments/qwen7b_gsm8k.yaml       # results.csv and headline.csv
```

Every command is idempotent. After a crash, rerun the same command: finished checkpoints and evaluations are reused.
`REPRODUCE.md` covers LSP, P+R, the baselines, the other cells, the recovery attacks and how the paper's numbers
are computed.

## Third-party code

The vendored IFEval scorer, open-instruct's IFEval verifiers and the LSP implementation keep their licences; see
`THIRD_PARTY_NOTICES.md` and `src/noiseforgetting/vendor/PROVENANCE.md`.
