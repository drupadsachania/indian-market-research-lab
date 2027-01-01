"""Which board-meeting records does the package parser not produce, and do they end up inside the previous record's text?"""
import re,zipfile
from _db import con
c=con(); root="C:/Users/Drupad/Quants Finance/indian-market-research-lab/"
def txt(d):
    p=c.execute("select f.local_path from pr_file_status s join raw_files f on f.file_id=s.raw_file_id where member='bm' and file_date=?",[d]).fetchone()[0]; z=zipfile.ZipFile(root+p)
    return z.read([n for n in z.namelist() if n.lower().startswith('bm')][0]).decode('latin-1')
pat=re.compile(r'([A-Z0-9&\-]{1,20})\s*:\s*(\d{1,2}-[A-Za-z]{3}-\d{4})\s*:')
for d in ('2023-05-26','2026-11-02'):
    have={(s,str(m)) for s,m in c.execute("select symbol,strftime(meeting_date,'%d-%b-%Y') from board_meetings where file_date=?",[d]).fetchall()}
    for l in txt(d).splitlines():
        k=pat.findall(l)
        if len(k)!=1 or (k and (k[0][0],k[0][1].title()) not in have):
            if k: print(d,repr(l[:230]))
q=c.execute("select count(*),count(*) filter(where regexp_matches(purpose_text,':\\s*\\d{1,2}-[A-Za-z]{3}-\\d{4}\\s*:')) merged, count(*) filter(where regexp_matches(purpose_text,':\\s*\\d{1,2}-[A-Za-z]{3}-\\d{4}\\s*:') and is_results) m_res from board_meetings").fetchone(); print('rows, rows with another record inside, of which results',q)
