"""Check compiled PDF completeness and render full pages for visual review."""
from pathlib import Path
import hashlib,json,re,sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/".cache/report-tools/python"))
import pymupdf as fitz
REPORT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/"project_records/academic_report"
PDF=REPORT/"main.pdf"
doc=fitz.open(PDF)
pages=[page.get_text() for page in doc]
text=re.sub(r"\s+"," "," ".join(pages))
required=["Giới thiệu","Cơ sở lý thuyết","Dữ liệu và phương pháp","Thiết kế và triển khai",
          "Kết quả thực nghiệm","Kết luận và hướng phát triển","Tài liệu tham khảo",
          "Thông tin tái lập","0,9257","0,7919","0,790387","0,977287"]
# PDF extraction may omit spaces between Vietnamese glyph runs.
compact=lambda s: re.sub(r"\s+", "", s).casefold()
missing=[s for s in required if compact(s) not in compact(text)]
log=(REPORT/"main.log").read_text(encoding="utf-8",errors="replace")
fatal=[line for line in log.splitlines() if line.startswith("!") or
       "undefined references" in line or "undefined citations" in line or
       "Missing character:" in line or
       re.search(r"(Reference|Citation).*undefined",line)]
review=ROOT/".cache/report-tools/pdf-review"/REPORT.name
review.mkdir(parents=True,exist_ok=True)
page_info=[]
for i,(page,t) in enumerate(zip(doc,pages)):
    page_info.append({"page":i+1,"characters":len(t.strip()),"images":len(page.get_images()),
                      "first_text":re.sub(r"\s+"," ",t)[:180]})
    page.get_pixmap(dpi=100).save(review/f"page-{i+1:02d}.png")
result={"status":"PASS" if not missing and not fatal else "FAIL",
        "pdf_sha256":hashlib.sha256(PDF.read_bytes()).hexdigest(),
        "page_count":len(doc),"missing_content":missing,"latex_errors":fatal,
        "overfull_boxes":len(re.findall(r"Overfull \\[hv]box",log)),
        "underfull_boxes":len(re.findall(r"Underfull \\[hv]box",log)),
        "page_summary":page_info,"visual_review":"PENDING",
        "engine":"Tectonic 0.17.0 / XeTeX, official TeX Live 2022 bundle",
        "overleaf":"NOT_RUN"}
(REPORT/"BUILD_CHECK.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="page_summary"},ensure_ascii=False,indent=2))
print(json.dumps(page_info,ensure_ascii=False,indent=2))
if result["status"]!="PASS":raise SystemExit(1)
