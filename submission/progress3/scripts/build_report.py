"""Typeset REPORT.md as editable Word and export to A4 PDF using LibreOffice."""
from pathlib import Path
import argparse
import copy
import re
import shutil
import subprocess
import tempfile
import zipfile
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Inches, Pt, RGBColor
from lxml import etree

OUT = Path(__file__).resolve().parents[1]
REMOTE = 'https://github.com/mohamedfayez-3e3/franka_robot_rl/blob/submission/progress3-report/submission/progress3/'
NAME = 'Progress_3_Report'
MATH = [r'r_t=10(d_{t-1}-d_t)-0.01+100B_t-100J_t-C_t',
        r's_t=n\tau+\sum_i\max(0,\tau-\delta_i)',
        r'C_t=100\left(1-\exp\left[-0.05\,s_t/\tau\right]\right)\quad\text{(valid contact)}',
        r'y=r+\gamma(1-D)\,Q^{\prime}(s^{\prime},\mu^{\prime}(s^{\prime}))']
def equations(folder):
    path=folder/'math.docx'
    subprocess.run(['pandoc','-f','markdown','-o',str(path)],input='\n\n'.join('$$'+eq+'$$' for eq in MATH),text=True,check=True)
    with zipfile.ZipFile(path) as z:
        tree=etree.fromstring(z.read('word/document.xml'))
    return tree.findall('.//'+qn('m:oMath'))
def element(tag,**attrs):
    e=OxmlElement(tag)
    for k,v in attrs.items():e.set(qn('w:'+k),v)
    return e
def hyperlink(p,label,url):
    h=OxmlElement('w:hyperlink'); target=url if '://' in url else REMOTE+url
    h.set(qn('r:id'),p.part.relate_to(target,RT.HYPERLINK,is_external=True))
    run=OxmlElement('w:r');props=OxmlElement('w:rPr');props.append(element('w:color',val='235273'));run.append(props)
    t=OxmlElement('w:t');t.text=label;run.append(t);h.append(run);p._p.append(h)
def rich(p,s):
    for part in re.split(r'(\*\*[^*]+\*\*|\[[^\]]+\]\([^\)]+\))',s):
        if part.startswith('**'):p.add_run(part[2:-2]).bold=True
        elif re.fullmatch(r'\[[^\]]+\]\([^)]+\)',part):
            label,url=part[1:-1].split('](',1);hyperlink(p,label,url)
        else:p.add_run(part)
    return p
def setup(doc):
    s=doc.sections[0];s.page_height=Cm(29.7);s.page_width=Cm(21);s.top_margin=Cm(2.0);s.bottom_margin=Cm(1.8);s.left_margin=Cm(2.15);s.right_margin=Cm(2.15)
    s.header_distance=Cm(.85);s.footer_distance=Cm(.8);s.different_first_page_header_footer=True
    normal=doc.styles['Normal'];normal.font.name='Liberation Serif';normal.font.size=Pt(12)
    normal.paragraph_format.line_spacing=1.17;normal.paragraph_format.space_after=Pt(7)
    for k,sz in [('Title',34),('Heading 1',23),('Heading 2',21)]:
        style=doc.styles[k];style.font.name='Liberation Sans';style.font.size=Pt(sz);style.font.bold=True;style.font.color.rgb=RGBColor(0,0,0)
        style.paragraph_format.space_after=Pt(12);style.paragraph_format.space_before=Pt(0)
    for style in ['Caption','Footer','Header']:
        st=doc.styles[style];st.font.name='Liberation Sans';st.font.size=Pt(9);st.font.color.rgb=RGBColor.from_string('344E5C');st.font.italic=False
    for k in ['Header','Footer']:
        doc.styles[k].paragraph_format.tab_stops.clear_all()
    for border in doc.styles['Title']._element.findall('.//'+qn('w:pBdr')):
        border.getparent().remove(border)
    h=s.header.paragraphs[0];h.text='AIN SHAMS UNIVERSITY     /     MCT464';h.paragraph_format.tab_stops.add_tab_stop(Cm(16.7),WD_TAB_ALIGNMENT.RIGHT)
    h.add_run('\tROBOTICS AND REINFORCEMENT LEARNING')
    f=s.footer.paragraphs[0];f.text='TEAM 10     /     PROGRESS 3';f.paragraph_format.tab_stops.add_tab_stop(Cm(16.7),WD_TAB_ALIGNMENT.RIGHT);f.add_run('\t')
    fld=element('w:fldSimple',instr='PAGE');f._p.append(fld)
    doc.core_properties.author='Mohamed Fayez Mohamed';doc.core_properties.title='Reinforcement Learning-Based Obstacle Avoidance for Franka Panda Robot'
def cover(doc):
    p=doc.add_paragraph();p.paragraph_format.space_before=Pt(36);r=p.add_run('AIN SHAMS UNIVERSITY');r.bold=True;r.font.name='Liberation Sans';r.font.size=Pt(16)
    doc.add_paragraph('MCT464 – Selected Topics in Robotics & AI')
    p=doc.add_paragraph();p.paragraph_format.space_before=Pt(53);p.add_run('PROGRESS 3   /   ENGINEERING REPORT').bold=True
    doc.add_paragraph('Reinforcement Learning-Based Obstacle Avoidance for Franka Panda Robot',style='Title')
    p=doc.add_paragraph('DDPG training, policy transfer and the unresolved Stage 2 obstacle task');p.runs[0].italic=True;p.runs[0].font.size=Pt(16)
    p=doc.add_paragraph();p.paragraph_format.space_before=Pt(45);p.add_run('Mohamed Fayez Mohamed').bold=True
    doc.add_paragraph('Student ID 22P0078    ·    Team 10')
    doc.add_paragraph('Instructor     Dr. Diaa Emad')
    doc.add_paragraph('14 December 2026')
def table(doc,lines,n):
    vals=[[v.strip() for v in x.strip('|').split('|')] for x in lines if not re.fullmatch(r'[| :\-]+',x)]
    cols=len(vals[0]);spec={1:[1.13]+[.78]*7,2:[2.8,1.22,1.22,1.22],3:[1.35,2.4,2.82],4:[.89,2.39,3.29],5:[3.1,3.47],6:[.58,2.12,1.06,2.81],7:[2.05,1.16,2.08,1.28],8:[1.55,1.,1.04,.94,.84,1.20],9:[1.6,1.60,1.57,1.8],10:[4.26,2.31],11:[1.92,1.83,2.82],12:[2.40,.76,1.68,1.73],13:[1.80,1.11,1.84,1.82],14:[1.56,1.33,3.68],15:[.76,1.04,.74,1.10,1.24,1.69],16:[1.45,5.12]}[n]
    t=doc.add_table(rows=0,cols=cols);t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for c,w in zip(t.columns,spec):c.width=Inches(w)
    borders=OxmlElement('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:borders.append(element('w:'+side,val='single',sz='4',color='D9D9D9'))
    t._tbl.tblPr.append(borders)
    for j,row in enumerate(vals):
        tr=t.add_row();tr._tr.get_or_add_trPr().append(element('w:cantSplit'))
        if j==0:tr._tr.get_or_add_trPr().append(element('w:tblHeader'))
        for i,(c,value,w) in enumerate(zip(tr.cells,row,spec)):
            c.width=Inches(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;c._tc.get_or_add_tcPr().append(element('w:shd',fill='254859' if j==0 else ('F0F4F5' if j%2==0 else 'FFFFFF')))
            p=c.paragraphs[0];p.paragraph_format.space_before=Pt(3);p.paragraph_format.space_after=Pt(3);p.paragraph_format.line_spacing=1.04
            r=p.add_run(value);r.font.name='Liberation Sans';r.font.size=Pt(9.2);r.bold=j==0
            if j==0:r.font.color.rgb=RGBColor(255,255,255)
            if i>0 and re.fullmatch(r'[\d−–%,. /]+',value):p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    p=doc.add_paragraph();p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=Pt(4);p.add_run(' ').font.size=Pt(2)
def index_entry(doc,line):
    # Index markup carries a relative heading link followed by the PDF page.
    m=re.fullmatch(r'- (.+) · (\d+)',line)
    p=doc.add_paragraph();p.paragraph_format.space_after=Pt(3);p.paragraph_format.line_spacing=1.04
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16.55),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
    label=re.sub(r'\[([^\]]+)\]\(#[^)]*\)',r'\1',m[1])
    r=p.add_run(label+'\t'+m[2]);r.font.name='Liberation Sans';r.font.size=Pt(10.2)
def render(convert):
    doc=Document();setup(doc);cover(doc)
    pages=(OUT/'REPORT.md').read_text().split('<!-- page -->')
    with tempfile.TemporaryDirectory() as tmp:
        eqs=equations(Path(tmp));table_num=0
        for page in pages[1:]:
            lines=page.strip().splitlines();i=0
            while i<len(lines):
                line=lines[i].strip();i+=1
                if not line:continue
                if line.startswith('#'):
                    p=doc.add_heading(line.lstrip('# '),level=2 if line.startswith('###') else 1)
                    p.paragraph_format.page_break_before=i==1
                elif line.startswith('!['):
                    cap,path=line[2:-1].split('](',1);num=int(cap.split()[1].strip('.'))
                    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(2);p.paragraph_format.keep_with_next=True
                    kwargs={'height':Cm(7.6)} if num==1 else {'width':Cm(16.2)}
                    p.add_run().add_picture(str(OUT/path),**kwargs)
                elif line.startswith('*Figure '):doc.add_paragraph(line.strip('*'),style='Caption')
                elif line.startswith('**Table'):
                    table_num=int(line.split()[1].strip('.'));p=doc.add_paragraph(line.strip('*'),style='Caption');p.paragraph_format.keep_with_next=True
                elif line.startswith('|'):
                    j=i
                    while j<len(lines) and lines[j].startswith('|'):j+=1
                    table(doc,lines[i-1:j],table_num);i=j
                elif line.startswith('$$'):
                    n=int(re.search(r'\\tag\{(\d)\}',line)[1]);p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p._p.append(copy.deepcopy(eqs[n-1]));p.add_run('     ('+str(n)+')')
                elif line.startswith('- ') and ' · ' in line:index_entry(doc,line)
                else:rich(doc.add_paragraph(),line)
        doc.save(OUT/(NAME+'.docx'))
        if convert:
            binary=shutil.which('soffice') or shutil.which('libreoffice')
            if not binary:raise SystemExit('LibreOffice is required for PDF export')
            subprocess.run([binary,'-env:UserInstallation='+Path(tmp).as_uri()+'/profile','--headless','--convert-to','pdf:writer_pdf_Export','--outdir',str(OUT),str(OUT/(NAME+'.docx'))],check=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--docx-only',action='store_true')
    render(not parser.parse_args().docx_only)
