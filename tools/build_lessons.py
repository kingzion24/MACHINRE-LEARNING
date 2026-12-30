"""Turn every `model.py` into a Colab lesson, run it, and refresh the results tables.

    python tools/build_lessons.py            # all lessons
    python tools/build_lessons.py ranking    # only folders whose path contains "ranking"

Edit `model.py`, never `lesson.ipynb`: the notebook is made from the script.
"""

import json
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
GITHUB = "kingzion24/MACHINRE-LEARNING"
SETUP = f'''# Run this first. In Colab it downloads the project.
import os, sys

if "google.colab" in sys.modules and not os.path.exists("/content/ml"):
    !git clone -q --depth 1 https://github.com/{GITHUB}.git /content/ml
folder = "/content/ml" if os.path.exists("/content/ml") else os.getcwd()
while not os.path.exists(os.path.join(folder, "ml_tz")):
    folder = os.path.dirname(folder)
sys.path.insert(0, folder)'''


def colab_link(folder: str) -> str:
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{GITHUB}/blob/main/{folder}/lesson.ipynb)")


def cells_from(script: str):
    """Split a script at its `# %%` marks into text and code cells."""
    for part in re.split(r"^# %%", script, flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        body = body.strip("\n")
        if "[markdown]" in head:
            yield "text", "\n".join(re.sub(r"^# ?", "", line) for line in body.split("\n"))
        else:
            yield "code", body


def build(folder: str) -> dict:
    cells = []
    for kind, body in cells_from((ROOT / folder / "model.py").read_text(encoding="utf-8")):
        if kind == "text" and not cells:
            title, rest = body.split("\n", 1)
            cells.append(nbformat.v4.new_markdown_cell(f"{title}\n\n{colab_link(folder)}\n{rest}"))
            cells.append(nbformat.v4.new_code_cell(SETUP))
        elif kind == "text":
            cells.append(nbformat.v4.new_markdown_cell(body))
        else:
            cells.append(nbformat.v4.new_code_cell(body))
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}, "colab": {"provenance": []}})

    # One extra cell hands the scores back to us. It is removed again before saving.
    notebook.cells.append(nbformat.v4.new_code_cell(
        "import json, ml_tz; print(json.dumps(ml_tz.RESULTS))"))
    NotebookClient(notebook, timeout=1200, resources={"metadata": {"path": str(ROOT / folder)}}).execute()
    results = json.loads(notebook.cells.pop()["outputs"][0]["text"])
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
    nbformat.validate(notebook)
    nbformat.write(notebook, ROOT / folder / "lesson.ipynb")

    first = cells[0]["source"]
    return {"title": first.split("\n")[0].lstrip("# "),
            "industry": re.search(r"\*\*Industry:\*\* ([^·\n]+)", first)[1].strip(),
            "model": re.search(r"\*\*Model:\*\* ([^·\n]+)", first)[1].strip(), **results[-1]}


def table(results: dict, folders: list[str], base: str) -> str:
    rows = ["| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |", "|---|---|---|---|---|"]
    for folder in folders:
        r = results[folder]
        files = folder.removeprefix(base).lstrip("/")
        link = f"https://colab.research.google.com/github/{GITHUB}/blob/main/{folder}/lesson.ipynb"
        better = "↑" if r["better"] == "higher" else "↓"
        mark = {"model wins": "✅ wins", "simple way wins": "❌ loses"}.get(r["verdict"], "➖ draws")
        rows.append(f"| [{r['title']}]({link}) ([files]({files})) | {r['industry'].split(' and ')[0]} | {r['model']} | "
                    f"{r['measure']} {better}: **{r['score']}** or {r['simple']} ({r['simple_name']}) | {mark} |")
    return "\n".join(rows)


def main():
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    store = ROOT / "tools" / "results.json"
    results = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    folders = sorted(str(p.parent.relative_to(ROOT).as_posix()) for p in ROOT.glob("[1-6]_*/**/model.py")
                     if "sales_rnn" not in p.parts)
    for folder in folders:
        if wanted in folder:
            print("building", folder, flush=True)
            results[folder] = build(folder)
            store.write_text(json.dumps(results, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    # Refresh every README that contains the two table marks.
    for readme in [ROOT / "README.md", *ROOT.glob("[1-6]_*/README.md"), *ROOT.glob("[1-6]_*/*/README.md")]:
        text = readme.read_text(encoding="utf-8")
        base = readme.parent.relative_to(ROOT).as_posix()
        base = "" if base == "." else base

        def fill(match):
            chosen = [f for f in sorted(results) if f.startswith(match[1])]
            return f"<!-- table:{match[1]} -->\n{table(results, chosen, base)}\n<!-- end -->"

        readme.write_text(re.sub(r"<!-- table:(\S*) -->.*?<!-- end -->", fill, text, flags=re.S), encoding="utf-8")


if __name__ == "__main__":
    main()
