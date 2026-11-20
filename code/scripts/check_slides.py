"""Validate and render the compiled presentation; package only portable sources."""
from pathlib import Path
import hashlib,json,re,sys,zipfile
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.cache/report-tools/python'))
import pymupdf
from PIL import Image,ImageDraw
R=ROOT/'project_records/presentation'
doc=pymupdf.open(R/'main.pdf')
log=(R/'main.log').read_text(encoding='utf-8',errors='replace')
errors=[l for l in log.splitlines() if l.startswith('!') or 'Missing character:' in l or 'Overfull' in l or re.search(r'(Citation|Reference).*undefined',l)]
if len(doc)!=22:errors.append(f'Expected 22 pages, got {len(doc)}')
out=ROOT/'.cache/report-tools/slides-review'
out.mkdir(exist_ok=True)
for i,p in enumerate(doc):
    if abs(p.rect.width/p.rect.height-16/9)>.01:errors.append(f'Wrong aspect page {i+1}')
    if len(p.get_text().strip())<80:errors.append(f'Sparse/empty page {i+1}')
    p.get_pixmap(dpi=120).save(out/f'{i+1:02d}.png')
for start in range(0,len(doc),6):
    sheet=Image.new('RGB',(1280,1140),'#dddddd')
    draw=ImageDraw.Draw(sheet)
    for k in range(start,min(start+6,len(doc))):
        im=Image.open(out/f'{k+1:02d}.png')
        im.thumbnail((620,349))
        x=(k-start)%2*640+10;y=(k-start)//2*380+24
        sheet.paste(im,(x,y));draw.text((x,y-17),f'Slide {k+1}',fill='black')
    sheet.save(out/f'overview-{start+1:02d}.png')
result={'status':'PASS' if not errors else 'FAIL','pages':len(doc),'errors':errors,'pdf_sha256':hashlib.sha256((R/'main.pdf').read_bytes()).hexdigest(),'engine':'Tectonic 0.17.0 / XeTeX','overleaf':'NOT_RUN','visual_review':'PENDING','live_demo':'NOT_RUN'}
(R/'BUILD_CHECK.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
if errors:raise SystemExit(1)
archive=ROOT/'project_records/PromptAlign_Slides_Overleaf.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(R.rglob('*')):
        if p.is_file() and (p.parent!=R or p.name in {'main.tex','README.md','SPEAKER_NOTES.md','BUILD_CHECK.json'}):
            z.write(p,p.relative_to(R).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print('ZIP CRC PASS')
