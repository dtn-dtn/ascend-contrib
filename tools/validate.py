#!/usr/bin/env python3
"""Validate registry, contribution metadata, placeholders and sensitive strings."""
import os
import re
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINDS = {"fix", "perf", "feature", "investigation"}
STATUSES = {"drafted", "posted", "under-review", "merged", "rejected", "workaround"}
REQUIRED = ("id", "title", "kind", "status", "axes", "upstream", "environment_refs", "evidence_level")
SENSITIVE = [
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),          # raw IPv4
    re.compile(r"sk-[A-Za-z0-9_-]{10,}"),                  # API key
    re.compile(r"(?i)(password|passwd|bearer\s+)[\s:=]"),  # credential
    re.compile(r"[A-Za-z]:[\\/]Users[\\/]"),           # local home path
]
PLACEHOLDER = re.compile(r"<(YOUR_|MODEL_|HW_|TOPIC_|YYYY)[^>]*>")


def load(p):
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    reg = load(os.path.join(ROOT, "registry.yaml"))
    env_ids = {
        load(os.path.join(ROOT, "environments", fn))["id"]
        for fn in os.listdir(os.path.join(ROOT, "environments"))
        if fn.endswith((".yaml", ".yml"))
    }
    errors, warnings = [], []
    seen = set()
    for item in reg["contributions"]:
        cid, rel = item["id"], item["path"]
        if cid in seen:
            errors.append("duplicate id: " + cid)
        seen.add(cid)
        mpath = os.path.join(ROOT, rel, "meta.yaml")
        if not os.path.isfile(mpath):
            errors.append("missing meta.yaml: " + rel)
            continue
        meta = load(mpath)
        for k in REQUIRED:
            if k not in meta:
                errors.append("%s: missing %s" % (cid, k))
        if meta.get("kind") not in KINDS:
            errors.append("%s: bad kind" % cid)
        if meta.get("status") not in STATUSES:
            errors.append("%s: bad status" % cid)
        for ax in ("framework", "model", "hardware", "topic"):
            if not meta.get("axes", {}).get(ax):
                errors.append("%s: empty axes.%s" % (cid, ax))
        for e in meta.get("environment_refs", []):
            if e not in env_ids:
                errors.append("%s: unknown environment_ref %s" % (cid, e))
        if meta.get("id") != cid:
            errors.append("%s: id mismatch in meta.yaml" % cid)
        parts = rel.replace("\\", "/").split("/")
        if (
            len(parts) != 5
            or parts[0] != "hardware"
            or parts[2] != "models"
            or parts[4] != cid
        ):
            errors.append("%s: path must be hardware/<hw>/models/<model>/<id>" % cid)
        else:
            hw_dir, model_dir = parts[1], parts[3]
            if not os.path.isfile(os.path.join(ROOT, "environments", hw_dir + ".yaml")):
                errors.append("%s: missing environments/%s.yaml" % (cid, hw_dir))
            if hw_dir not in meta.get("axes", {}).get("hardware", []):
                errors.append("%s: hardware dir %s not in axes.hardware" % (cid, hw_dir))
            if model_dir not in meta.get("axes", {}).get("model", []):
                errors.append("%s: model dir %s not in axes.model" % (cid, model_dir))
        posted = meta.get("status") != "drafted"
        for base, _, files in os.walk(os.path.join(ROOT, rel)):
            for fn in files:
                if not fn.endswith((".yaml", ".yml", ".md", ".py", ".sh", ".json", ".txt", ".diff", ".patch")):
                    continue
                fp = os.path.join(base, fn)
                text = open(fp, encoding="utf-8", errors="replace").read()
                r = os.path.relpath(fp, ROOT).replace("\\", "/")
                for pat in SENSITIVE:
                    if pat.search(text):
                        errors.append("sensitive string in %s (%s)" % (r, pat.pattern))
                if posted and PLACEHOLDER.search(text):
                    errors.append("unreplaced placeholder in posted contribution: " + r)
                elif PLACEHOLDER.search(text):
                    warnings.append("placeholder (ok while drafted): " + r)
    for w in warnings:
        print("WARN", w)
    for e in errors:
        print("ERROR", e)
    print("VALIDATION %s (%d contributions)" % ("FAILED" if errors else "OK", len(seen)))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
