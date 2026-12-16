# Paper: Parallelizing Differentiable Knapsack and Top-k Dynamic Programs on GPUs

NTU-PP-MiniConf 2026 paper in the PPoPP template (acmart, sigplan, 10pt). `main.tex` switches between two
versions with `\submissiontrue` and `\submissionfalse`:

* `submission.pdf` is the anonymous version with line numbers that was submitted for review. It is kept as
  submitted, and `make submission` rebuilds it only in submission mode.
* `camera-ready.pdf` is the final version with the authors, their student IDs and e-mails, and the
  Workload Distribution section, built with `make camera-ready` in camera-ready mode (the current mode).
  Its text is the submitted one plus a few sentences from the answers to the reviewers: the
  operator-specific part in the introduction, the number of tuning candidates and the fallback of L4 in
  Section 3, FP32 with the Gini regularizer in Section 4.9, Huang and Chou in the related work, and the
  bound on the end-to-end speedup and sub-warp packing in the conclusion.

`main.pdf` is the latest build of the current mode.

## Layout

```
main.tex                 document setup, mode switch, authors, \pn macro, acknowledgments
main.pdf                 latest build of the current mode
submission.pdf           anonymous version submitted for review (make submission)
camera-ready.pdf         final version with authors and Workload Distribution (make camera-ready)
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

Before uploading the camera-ready version:

```bash
python docs/paper/check_text.py      # no semicolons or dashes in prose, every number from \pn or a design constant, no \todo left
cd docs/paper && make camera-ready   # clean build, copied to camera-ready.pdf for upload
```

The Workload Distribution (`sections/workload.tex`) starts as a `\todo` placeholder, which
`check_text.py` reports until it is written. The sources now hold the camera-ready text, so switching to
`\submissiontrue` and running `make submission` here would overwrite `submission.pdf` with an anonymous
build of that text. To reproduce the submitted file, run `make submission` on commit 1e0da9a, the last one
that changed it. Its main text is at most 10 pages before the references, while the camera-ready version,
with its author block, may be longer.
