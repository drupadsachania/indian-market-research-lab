"""Independent look at raw PR zips: what is in 'an' files the loader called empty, and record counts on random files."""
import zipfile,re,random,collections
from _db import con
c=con(); root="C:/Users/Drupad/Quants Finance/indian-market-research-lab/"
def mem(fid,p):
    path=c.execute("select local_path from raw_files where file_id=?",[fid]).fetchone()[0]; z=zipfile.ZipFile(root+path)
    for n in z.namelist():
        if n.lower().startswith(p) and n.lower().endswith('.txt'): return z.read(n).decode('latin-1')
for d in ('2022-02-28','2022-05-04','2023-09-25'):
    r=c.execute("select raw_file_id,bytes,rows,status from pr_file_status where member='an' and file_date=?",[d]).fetchone()
    if not r: continue
    x=mem(r[0],'an'); ln=[l for l in x.splitlines() if l.strip()]; print(d,r[1:],len(ln),'NAV lines',sum('NAV' in l.upper() or 'net asset' in l.lower() for l in ln)); print('   ',[l[:150] for l in ln[1:400:100]])
rows=c.execute("select file_date,raw_file_id,rows from pr_file_status where member='bm' and status='loaded'").fetchall(); random.seed(1); tot=[0,0]
for d,f,n in random.sample(rows,60):
    x=mem(f,'bm'); k=len(re.findall(r':\s*(?:\d{1,2}-[A-Za-z]{3}-\d{4}|\d{4}-\d\d-\d\d|\d{1,2}/\d{1,2}/\d{4})\s*:',x)); tot[0]+=k; tot[1]+=n
    if k!=n: print('bm',d,'date fields',k,'records',n)
print('bm sample: date fields',tot[0],'parsed records',tot[1])
