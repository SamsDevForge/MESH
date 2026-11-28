"""Static manuscript checks; not scientific peer review."""
from pathlib import Path
import re
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
bib = (ROOT / "literature/references.bib").read_text()
keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)
errors = []
if len(keys) != len(set(keys)):
    errors.append("Duplicate BibTeX keys")
for path in ROOT.rglob("*"):
    if not path.is_file() or ".git" in path.parts or "archive" in path.parts or "_output" in path.parts or "generated" in path.parts:
        continue
    if path.suffix in (".yml", ".yaml", ".cff"):
        try:
            yaml.safe_load(path.read_text())
        except yaml.YAMLError as exc:
            errors.append(f"{path}: {exc}")
    if path.suffix not in (".md", ".qmd"):
        continue
    text = path.read_text()
    if path.suffix == ".qmd":
        try:
            yaml.safe_load(text.split("---", 2)[1])
        except (IndexError, yaml.YAMLError) as exc:
            errors.append(f"{path}: invalid front matter: {exc}")
        labels = re.findall(r"\{#((?:fig|eq|tbl|sec)-[\w-]+)", text)
        if len(labels) != len(set(labels)):
            errors.append(f"{path}: duplicate cross-reference labels")
        for key in re.findall(r"(?<!\w)@([\w-]+)", text):
            if key.startswith(("fig-", "eq-", "tbl-", "sec-")):
                if key not in labels:
                    errors.append(f"{path}: unresolved cross-reference {key}")
            elif key not in keys:
                errors.append(f"{path}: missing citation {key}")
        if text.count("$$") % 2:
            errors.append(f"{path}: unbalanced display math delimiters")
    # Inline Markdown links, excluding URLs and fragment-only links.
    clean = re.sub(r"\x60{3}[\s\S]*?\x60{3}", "", text)
    for target in re.findall(r"\]\(([^)\s]+)\)", clean):
        if re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|#)", target):
            continue
        local = target.split("#", 1)[0]
        if local and not (path.parent / local).exists():
            errors.append(f"{path.relative_to(ROOT)}: missing link {local}")
if errors:
    print("\n".join(errors))
    sys.exit(1)
print("Static YAML, citation keys, cross-reference labels, and local link checks passed.")
