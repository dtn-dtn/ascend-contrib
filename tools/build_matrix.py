#!/usr/bin/env python3
"""Regenerate the contribution matrix inside README.md from meta.yaml files."""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
START, END = "<!-- MATRIX:START -->", "<!-- MATRIX:END -->"


def load(p):
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    reg = load(os.path.join(ROOT, "registry.yaml"))
    rows = []
    for item in reg["contributions"]:
        m = load(os.path.join(ROOT, item["path"], "meta.yaml"))
        a = m["axes"]
        rows.append((
            ", ".join(a["framework"]),
            ", ".join(a["model"]),
            ", ".join(a["hardware"]),
            ", ".join(a["topic"]),
            m["kind"],
            m["status"],
            m["title"],
            "`%s`" % item["path"],
        ))
    rows.sort()
    lines = [
        "| Framework | Model | Hardware | Topic | Kind | Status | Title | Path |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    block = START + "\n" + "\n".join(lines) + "\n" + END
    rp = os.path.join(ROOT, "README.md")
    txt = open(rp, encoding="utf-8").read()
    if START not in txt or END not in txt:
        raise SystemExit("matrix markers missing in README.md")
    pre, rest = txt.split(START, 1)
    _, post = rest.split(END, 1)
    open(rp, "w", encoding="utf-8", newline="\n").write(pre + block + post)
    print("matrix updated:", len(rows), "entries")


if __name__ == "__main__":
    main()
