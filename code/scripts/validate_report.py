"""Static LaTeX/evidence checks and packaging, not a TeX compiler."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import zipfile
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "project_records/academic_report"
errors = []
sources = {}

def expand(path, stack=()):
    assert path not in stack, f"Recursive input: {path}"
    s = path.read_text(encoding="utf-8")
    sources[path] = s
    def repl(m):
        p = REPORT / m.group(1)
        if not p.suffix:
            p = p.with_suffix(".tex")
        if not p.is_file():
            errors.append(f"Missing input {p}")
            return ""
        return expand(p, stack + (path,))
    return re.sub(r"\\input\{([^}]+)\}", repl, s)

text = expand(REPORT / "main.tex")
labels = re.findall(r"\\label\{([^}]+)\}", text)
refs = re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", text)
errors += [f"Duplicate label {x}" for x,n in Counter(labels).items() if n>1]
errors += [f"Missing label {x}" for x in set(refs)-set(labels)]
bib = (REPORT / "references.bib").read_text(encoding="utf-8")
keys = re.findall(r"@\w+\{([^,]+),", bib)
cites = {x.strip() for group in re.findall(r"\\cite\{([^}]+)\}",text) for x in group.split(",")}
errors += [f"Missing citation {x}" for x in cites-set(keys)]
assert 10 <= len(keys) <= 20
for p,s in sources.items():
    for m in re.finditer(r"\\(?:section|subsection)\{[^}]+\}",s):
        if not s[m.end():].lstrip().startswith(r"\label{"):
            errors.append(f"Unlabelled section in {p.name}")
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", s):
        if m[1] == "begin":
            stack.append(m[2])
        elif not stack or stack.pop() != m[2]:
            errors.append(f"Environment mismatch {p.name}: {m[0]}")
    if stack:
        errors.append(f"Unclosed environments {p.name}: {stack}")
    if "\ufffd" in s:
        errors.append(f"Invalid Unicode {p.name}")
    for alignment in re.finditer(r"\\begin\{tabularx?\}.*?\\end\{tabularx?\}", s, re.S):
        if r"\input{" in alignment[0]:
            errors.append(f"Input inside table alignment: {p.name}")
for m in re.finditer(r"\\begin\{(figure|table|algorithm)\}.*?\\end\{\1\}",text,re.S):
    body = m[0]
    label = re.search(r"\\label\{([^}]+)\}", body)
    if not label or r"\caption{" not in body:
        errors.append("Float without caption/label")
        continue
    if "\\ref{"+label[1]+"}" not in text[:m.start()]:
        errors.append(f"Float not referenced before appearance: {label[1]}")
    if m[1] == "table" and body.find(r"\caption") > body.find(r"\begin{tabular"):
        errors.append(f"Caption below table: {label[1]}")
for name in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
    if not (REPORT/name).is_file():
        errors.append("Missing figure "+name)
image_checks = []
for p in (REPORT/"figures").glob("web_*.png"):
    with Image.open(p) as im:
        dpi = im.info.get("dpi", (0,0))
        ok = min(dpi) >= 299 and im.width/(15.5/2.54) >= 300
        image_checks.append({"file":p.name,"size":im.size,"dpi":dpi,"pass":ok})
        if not ok:
            errors.append("Low print resolution "+p.name)
for item in json.loads((REPORT/"evidence/sources.json").read_text(encoding="utf-8")):
    if hashlib.sha256((REPORT/item["copy"]).read_bytes()).hexdigest() != item["sha256"]:
        errors.append("Evidence checksum mismatch "+item["copy"])
capture = json.loads((REPORT/"figures/capture_evidence.json").read_text(encoding="utf-8"))
assert capture["status"] == "PASS" and len(capture["steps"]) == 3
build_path = REPORT/"BUILD_CHECK.json"
build = json.loads(build_path.read_text(encoding="utf-8")) if build_path.exists() else {}
result = {
    "static_status":"PASS" if not errors else "FAIL", "errors":errors,
    "compiler_status":build.get("status","NOT_VERIFIED"),
    "overleaf_status":"NOT_RUN", "pdf_visual_review":build.get("visual_review","NOT_RUN"),
    "tex_files":len(sources), "bib_entries":len(keys), "cited_keys":len(cites),
    "labels":len(labels), "references":len(refs),
    "figures":text.count(r"\begin{figure}"), "tables":text.count(r"\begin{table}"),
    "image_checks":image_checks,
    "limitations":["Administrative fields and actual contribution pending user input",
                   "Static checks do not establish LaTeX compilation or final layout"]}
(REPORT/"VALIDATION.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="image_checks"},ensure_ascii=False,indent=2))
if errors:
    raise SystemExit(1)
archive = ROOT/"project_records/PromptAlign_Overleaf.zip"
excluded = {".aux",".log",".toc",".lof",".lot",".out",".bbl",".blg",".xdv",".synctex"}
with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(REPORT.rglob("*")):
        if p.is_file() and p.suffix not in excluded and p.name!="main.pdf":
            z.write(p,p.relative_to(REPORT).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and "main.tex" in z.namelist()
print(f"ZIP CRC PASS: {archive.name} ({archive.stat().st_size} bytes)")
