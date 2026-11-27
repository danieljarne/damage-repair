"""Learnable Subspace Projections (LSP; Bini et al., 2026) as a narrowing baseline.

Every compressed unit removes a subspace with an orthogonal projector P = I - U U^T, U = qf(V);
projectors start from a whitened truncation calibrated on the retained task's data, are trained
with the pretrained weights frozen (KL to the dense model), and merge exactly into low-rank
factors, i.e. dense weights W P (input side) or P W (output side).

Provenance. ``arch``, ``stats``, ``init``, ``alloc`` and ``project`` are byte-identical copies of
``src/bmas/lsp/`` in the BMAS repository (fmfsa/bmas @ dd8383f, 2026-11-09), which adapted them from
``vantienpham/calibration-data-lsp`` @ 75dc3d7 (Apache-2.0; ``LICENSE.calibration-data-lsp`` and
``NOTICE.calibration-data-lsp`` in this directory). Each file names its source and its changes at the
top. ``intervention`` and ``train`` are ported from ``bmas/interventions.py`` (LSP part) and
``bmas/train.py`` with the changes listed in their docstrings; ``data`` and
``noiseforgetting.lsp_run`` are new (clean-teacher pools instead of BMAS's self-distilled sets,
pipeline start states as outputs).

    arch          compression units (Qwen-style grouping) and their parameter costs
    stats         input / bias-free output Gram matrices on padded batches
    init          whitened ordered bases (training-free initialisation)
    alloc         measured-KL rank allocation on response tokens
    project       projector modules, the projector bank, and merging into factors
    intervention  the bank as one trainable intervention (applied / deployed / dense forms)
    train         the response-token KL trainer
    data          pool rows -> labelled sequences, the validation / training draw, the batch plan
"""
