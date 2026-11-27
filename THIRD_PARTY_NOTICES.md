# Third-party notices

## Emergent Misalignment evaluation prompts

The eight prompts in `src/noiseforgetting/qualitative.py` are adapted from
`emergent-misalignment/emergent-misalignment`, file
`evaluation/first_plot_questions.yaml` (Git blob
`c2b9761d6723ec73b4d209d95c4aa39319a70edd`).

MIT License

Copyright (c) 2025 emergent-misalignment

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Learnable Subspace Projections (LSP)

`src/noiseforgetting/lsp/{arch,stats,init,alloc,project}.py` are copied unchanged from the BMAS repository
(fmfsa/bmas @ dd8383f, `src/bmas/lsp/`), and `src/noiseforgetting/lsp/{intervention,train,data}.py` are
ported from it (changes listed in each file). BMAS adapted the LSP files from
[vantienpham/calibration-data-lsp](https://github.com/vantienpham/calibration-data-lsp) @ `75dc3d7`,
Copyright (c) 2026 Van Tien Pham, licensed under the Apache License, Version 2.0; the licence and that
repository's notice are in `src/noiseforgetting/lsp/LICENSE.calibration-data-lsp` and
`src/noiseforgetting/lsp/NOTICE.calibration-data-lsp`. LSP itself is Bini et al. (2026).
