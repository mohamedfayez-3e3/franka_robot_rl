"""Extract saved output, never execute MATLAB. Run from any directory in the checkout."""
from pathlib import Path
import base64
import csv
import io
import re
import subprocess
import zipfile
from xml.etree import ElementTree as ET

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
BASE = '7c2af8d04a79b07275f28d743875a56a6f38fa8b'
REPO = 'https://github.com/mohamedfayez-3e3/franka_robot_rl'
def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)

def archive(ref, name):
    return zipfile.ZipFile(io.BytesIO(git('show', f'{ref}:{name}')))

def output(z):
    name = next(n for n in z.namelist() if n.replace('\\','/') == 'matlab/output.xml')
    return ET.fromstring(z.read(name))

def main():
    for ref, key in [('dcda846','stage1'), ('98f1a06','stage2-resume'), ('c7f09da','action-increment'),
                     ('ff6ceb1','cleanup-rng'), ('0597afa','resume-error'), ('522aa41','cleanup-error')]:
        full = git('rev-parse',ref).decode().strip()
        with archive(full,'untitled2.mlx') as z:
            records = [re.sub(r'</?(?:a|strong|em|b|i)(?:\s+[^>]*)?>', '', e.text) for e in output(z).iter('text') if e.text]
        (OUT/'evidence'/f'{key}.txt').write_text(
            f'Saved MATLAB output. {REPO}/blob/{full}/untitled2.mlx\n\n'+'\n'.join(line.rstrip() for line in '\n'.join(records).splitlines()).strip()+'\n', encoding='utf-8')
    with archive(BASE,'start.mlx') as z:
        image = next(e.text for e in output(z).iter('figureUri') if e.text.startswith('data:image/png;base64,'))
        (OUT/'figures/01-robot.png').write_bytes(base64.b64decode(image.split(',',1)[1]))
    (OUT/'figures/09-stage1.png').write_bytes(git('show',BASE+':Screenshot 2026-12-13 180843.png'))
    with (OUT/'evidence/merged-prs.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,lineterminator='\n'); w.writerow(['PR','Merge commit','URL','Files changed against first parent'])
        for line in reversed(git('log',BASE,'--first-parent','--format=%H %s').decode().splitlines()):
            match=re.match(r'(\w+) Merge pull request #(\d+) ',line)
            if match and 8<=int(match[2])<=19:
                h=match[1]
                files=git('diff','--name-only',h+'^1',h).decode().splitlines()
                w.writerow([match[2],h,REPO+'/pull/'+match[2],'; '.join(files)])
if __name__=='__main__':
    main()
