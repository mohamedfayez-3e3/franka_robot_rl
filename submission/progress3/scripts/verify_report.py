"""Check publication files, page references and source-data agreement without MATLAB."""
import csv
from pathlib import Path
import re
import zipfile
import fitz
from PIL import Image
from docx import Document
from docx.oxml.ns import qn

OUT = Path(__file__).resolve().parents[1]
def rows(name):
    with (OUT/'tables'/name).open(encoding='utf-8') as f: return list(csv.DictReader(f))
def values(table):
    return [[cell.text.replace('−','-') for cell in row.cells] for row in table.rows[1:]]
def numbers(row):return [float(x) for x in row]
def main():
    docpath=OUT/'Progress_3_Report.docx'
    with zipfile.ZipFile(docpath) as z: assert z.testzip() is None
    doc=Document(docpath)
    assert len(doc.tables)==16 and len(doc.inline_shapes)==22
    assert len(doc.element.findall('.//'+qn('m:oMath')))==4
    report=(OUT/'REPORT.md').read_text(encoding='utf-8')
    pages=report.split('<!-- page -->')
    figures=re.findall(r'!\[Figure (\d+)\.[^\n]+?\]\((figures/[^)]+)\)',report)
    assert [int(n) for n,_ in figures]==list(range(1,23))
    for _,file in figures:
        with Image.open(OUT/file) as image:
            assert image.width>=1100
            image.verify()
    with fitz.open(OUT/'Progress_3_Report.pdf') as pdf:
        assert len(pages)==len(pdf)==30
        texts=[' '.join(p.get_text().split()) for p in pdf]
        for i,(md,page) in enumerate(zip(pages,pdf)):
            assert abs(page.rect.width-595.28)<1 and abs(page.rect.height-841.89)<1
            title=md.strip().splitlines()[0].lstrip('# ')
            assert title in texts[i],title
            assert '\ufffd' not in texts[i]
            for caption in re.findall(r'^(?:\*Figure |\*\*Table )(\d+)\.',md,re.M):
                assert ' '+caption+'.' in texts[i]
        for kind,identifier,target in re.findall(r'^- (Figure|Table) (\d+)\..+ · (\d+)$',report,re.M):
            assert kind+' '+identifier+'.' in texts[int(target)-1]
        for name,page in re.findall(r'^- \[([^\]]+)\]\(#[^)]+\) · (\d+)$',report,re.M):
            assert name in texts[int(page)-1]
    arms=rows('recovery.csv')
    for arm,train,det in zip(arms,values(doc.tables[7]),values(doc.tables[8])):
        assert arm['Experiment']==train[0]==det[0]
        assert numbers(list(arm.values())[1:6])==numbers(train[1:])
        assert numbers(list(arm.values())[6:])==numbers(det[1:])
    for r,stored in zip(rows('reward.csv'),values(doc.tables[11])):
        assert numbers(list(r.values())[1:])==numbers(stored[1:])
    random=rows('random.csv')
    assert len(random)==10 and sum(r['Status']=='Collision' for r in random)==6
    assert min(float(r['Minimum_distance_m']) for r in random)==0.34007
    for r,stored in zip(random,values(doc.tables[14])):
        assert list(r.values())==stored
    assert abs(-.01*(1-.99**400)/.01-(-.98205))<.00001
    assert round(-4.0412+42.7818,4)==38.7406
    assert 12414+60000+10105==82519
    for f in [OUT/'REPORT.md',OUT/'README.md',OUT/'evidence/local-results.md']:
        for target in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):
            if not target.startswith(('http:', 'https:', '#')): assert (f.parent/target).exists(),target
    with (OUT/'evidence_manifest.csv').open(encoding='utf-8') as f:manifest=list(csv.DictReader(f))
    assert len({r['Evidence ID'] for r in manifest})==len(manifest)
    for r in manifest: assert (OUT.parents[1]/r['Source file']).exists()
    print(f'{len(pages)} A4 pages, 22 figures, 16 editable tables, 4 native equations and {len(manifest)} evidence records verified.')
if __name__=='__main__':main()
