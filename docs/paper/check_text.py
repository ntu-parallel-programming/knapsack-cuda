"""Checks of the paper sources before a build (run from the repository root or docs/paper).

    python docs/paper/check_text.py

* no semicolons and no ``--``/``---`` dashes in the prose of sections/*.tex and generated/*.tex
  (comments, math and BibTeX are not prose),
* every \\pn{key} used by the sections is defined in generated/numbers.tex,
* no \\todo{} placeholder is left (the camera-ready Workload Distribution starts as one),
* every number written in the prose (figure descriptions included) is either a \\pn{} value or one of the
  design constants listed in ALLOWED (facts about the code, the hardware or the problem definition, not
  measurements).

Exits with status 1 and prints each problem.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Numbers that are design constants, not measurements (each with where it comes from).
ALLOWED = {
    "0", "1", "2", "3", "4", "5", "8", "10", "25", "32", "50", "64", "99", "100", "101", "128", "250",
    "256", "500", "1000", "1024", "4096", "000", "2.75", "1.5", "0-1", "1/64", "72", "2027", "16",
    "11", "688",  # row widths (C + 1) of the ablation shapes S4 and S2
}  # fmt: skip
STRIP = [
    (re.compile(r"(?<!\\)%.*"), ""),  # comments
    (re.compile(r"\\pn\{[^}]*\}"), "PN"),  # generated numbers
    (re.compile(r"\\(?:cite|ref|label|eqref|input|includegraphics|section|subsection)\*?(\[[^\]]*\])?\{[^}]*\}"), ""),
    (re.compile(r"\\Description\{"), ""),  # figure descriptions are prose too
    (re.compile(r"\$[^$]*\$"), "MATH"),  # inline math
    (re.compile(r"\\begin\{(equation|tikzpicture)\}.*?\\end\{\1\}", re.S), ""),
    (re.compile(r"\b(?:L[0-4]|S[1-7]|FP(?:32|64)|RTX~?4090|sm_89|Algorithms?~?[1-4](?:, [1-4])*(?: and [1-4])?)\b"), "NAME"),
    (re.compile(r"\b(?:Algorithm|Section|Table|Figure)s?~\S+"), "REF"),
    (re.compile(r"\{\d+pt\}|\d+(\.\d+)?\\(columnwidth|textwidth)"), ""),
    (re.compile(r"@\{\}|[lrcpX]\{[^}]*\}"), ""),
]


def prose(text: str) -> str:
    for pattern, repl in STRIP:
        text = pattern.sub(repl, text)
    return text


def main() -> int:
    problems = []
    numbers = (HERE / "generated" / "numbers.tex").read_text()
    defined = set(re.findall(r"\\csname pn@([^\\]+)\\endcsname", numbers))
    files = sorted((HERE / "sections").glob("*.tex")) + sorted((HERE / "generated").glob("tab_*.tex"))
    for path in files:
        raw = path.read_text()
        if "\\todo{" in raw:
            problems.append(f"{path.name}: unfinished \\todo{{}} placeholder")
        for key in re.findall(r"\\pn\{([^}]*)\}", raw):
            if key not in defined:
                problems.append(f"{path.name}: unknown number key {key}")
        text = prose(raw)
        for n, line in enumerate(text.splitlines(), 1):
            if ";" in line:
                problems.append(f"{path.name}:{n}: semicolon: {line.strip()}")
            if "--" in line:
                problems.append(f"{path.name}:{n}: dash: {line.strip()}")
            if path.parent.name == "sections":
                for number in re.findall(r"(?<![\w.\\])\d+(?:[./-]\d+)*(?![\w])", line):
                    if number not in ALLOWED:
                        problems.append(f"{path.name}:{n}: number {number} is not a \\pn value: {line.strip()}")
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problem(s) in {len(files)} files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
