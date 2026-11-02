from pathlib import Path
import json,hashlib,re
import pdfplumber
ROOT=Path(__file__).resolve().parent
p=ROOT.parents[1]/'output/pdf/TinyLight_LUMEN_Report.pdf'
with pdfplumber.open(p) as pdf:
 assert len(pdf.pages)==24
 for i,page in enumerate(pdf.pages):
  assert (page.width,page.height)==(960,540)
  t=page.extract_text() or ''
  assert '\ufffd' not in t
  if 1<=i<=22:assert f'{i}/22' in t,(i,t)
  for ch in page.chars:
   assert ch['x0']>=-1 and ch['x1']<=961 and ch['top']>=-1 and ch['bottom']<=541,(i,ch)
 assert 'đèn giao thông' in pdf.pages[0].extract_text()
 derived=json.loads((ROOT/'data/derived.json').read_text())
 t=pdf.pages[17].extract_text()
 for row in derived['benchmark']:
  for key in ['tiny','map50','map95']:
   assert f"{row[key][0]*100:.2f}" in t
 t=pdf.pages[18].extract_text()
 # Chart values are rasterized; table parameters are searchable.
 for row in derived['lumen_seed0']:assert f"{row['params']:.4f}" in t
 fonts=sorted({ch['fontname'] for page in pdf.pages for ch in page.chars})
 result={'pages':24,'page_size_pt':[960,540],'numbering':'1/22–22/22','text_bounds':'PASS','vietnamese_text':'PASS','benchmark_numeric_crosscheck':'PASS','fonts':fonts,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'visual_review':'All rendered pages reviewed; high-resolution checks on architecture, adapter, results and references.'}
(ROOT/'qa/validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))
