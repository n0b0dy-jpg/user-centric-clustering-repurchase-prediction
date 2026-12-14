"""由 .py 生成 .ipynb（按 `# %%` 分格）。改了代码后运行本文件即可同步。"""

from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent
MARKER = re.compile(r"^#\s*%%(\s*\[markdown\])?\s*$")


def split_cells(text: str):
    kind, buf, cells = "code", [], []
    for line in text.splitlines():
        m = MARKER.match(line)
        if m:
            if buf:
                cells.append((kind, buf))
            kind = "markdown" if m.group(1) else "code"
            buf = []
        else:
            buf.append(line)
    if buf:
        cells.append((kind, buf))
    return cells


def to_ipynb(py_path: Path) -> dict:
    cells = []
    for kind, lines in split_cells(py_path.read_text(encoding="utf-8")):
        if kind == "markdown":
            src = [re.sub(r"^#\s?", "", ln) for ln in lines]
            if not src:
                continue
            cells.append({"cell_type": "markdown", "metadata": {},
                          "source": [s + "\n" for s in src[:-1]] + [src[-1]]})
        else:
            cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                          "outputs": [],
                          "source": [ln + "\n" for ln in lines[:-1]] + [lines[-1]]})
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    for name in ["01_audit", "02_recluster", "03_experiment_matrix"]:
        src = HERE / f"{name}.py"
        dst = HERE / f"{name}.ipynb"
        dst.write_text(json.dumps(to_ipynb(src), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"生成 {dst.name}")
