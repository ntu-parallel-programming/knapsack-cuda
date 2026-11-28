# Paper: Parallelizing Differentiable Knapsack and Top-k Dynamic Programs on GPUs

NTU-PP-MiniConf 2026 submission in the PPoPP template (acmart, sigplan, 10pt). `main.pdf` is the compiled
submission version: anonymous, with line numbers. `submission.pdf` is the file uploaded for review, built
from a clean state with `make submission` (same content as `main.pdf` at that commit).

## Layout

```
main.tex                 document setup, \pn macro, acknowledgments
main.pdf, submission.pdf  compiled paper, and the copy uploaded for review (make submission)
sections/*.tex           text of each section (written by hand)
references.bib           references, each checked against the publisher or arXiv
figures/*.pdf            data figures, written by notebooks/evaluation.ipynb (do not edit)
generated/numbers.tex    every measured number as a macro, written by the notebook (do not edit)
generated/tab_*.tex      results tables, written by the notebook (do not edit)
check_text.py            style and number checks of the sources
acmart.cls, ACM-Reference-Format.bst, LICENSE-acmart.txt, Makefile, latexmkrc   from the template
```

## Regenerating figures, numbers and tables

Every measured value in the paper comes from `results/rtx4090/`: the main suites (`suite_a.csv`,
`suite_b.csv`, `ablation.csv`, `cpu_scaling.csv`), the follow-up run (`followup.csv`, from
`scripts/run_followup.sh`: more CPU thread counts, PyTorch as a CUDA graph, the fixed launch rule), the
launch latency (`latency.json`) and the Nsight Compute profiles (`profile.csv`). The last section of the
evaluation notebook ("Paper artifacts") writes `figures/` and `generated/`:

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/evaluation.ipynb --output-dir /tmp --output evaluation-executed.ipynb
```

The text quotes numbers as `\pn{key}`, for example `\pn{a.knap.l4.fp32.median}`. Each key is defined in
`generated/numbers.tex` with a comment that says how the value was computed, and the notebook also
lists all keys with their sources. An unknown key stops the build, so a typo cannot print a wrong or
empty value. Facts that `results/` does not record (the Windows and Ubuntu versions, nvcc and g++
versions) are set in `HOST_FACTS` of `src/knapsack_cuda/analysis/paper.py`.

## Building

Needs TeX Live 2023 or later (`latexmk`, `texlive-latex-extra`, `texlive-fonts-extra`,
`texlive-plain-generic`), or Overleaf with pdfLaTeX.

```bash
cd docs/paper && make
```

Before submitting:

```bash
python docs/paper/check_text.py   # no semicolons or dashes in prose, every number from \pn or a design constant
pdfinfo docs/paper/main.pdf       # no Author field
cd docs/paper && make submission  # clean build, copied to submission.pdf for upload
```

The text is at most 10 pages before the references. For the camera-ready version, switch
`\submissiontrue` to `\submissionfalse` in `main.tex`, fill in the authors, and add the Workload
Distribution section that the course requires.
