"""Does the COMMITTED parser (edited 18:35, after the 18:28 load) give what is in the tables? 150 random files."""
import random,zipfile
from pathlib import Path
from _db import con
from imrl.loaders import nse_pr_text as N
from imrl.config import load_yaml
c=con(); root="C:/Users/Drupad/Quants Finance/indian-market-research-lab/"; subs=load_yaml(Path('../../../config/events.yaml'))['nse_subjects']
fs=c.execute("select s.file_date,f.local_path from pr_file_status s join raw_files f on f.file_id=s.raw_file_id where member='bm' and s.status<>'missing'").fetchall(); random.seed(5); bad=[0,0]; n=[0,0]
for d,p in random.sample(fs,150):
    z=zipfile.ZipFile(root+p); g=lambda q:z.read(N._member(z,q,'.txt').filename).decode('latin-1')
    a={(r['symbol'],r['meeting_date'],r['purpose_hash'],r['is_results']) for r in N.parse_board_meetings(g('bm'))[0]}; b=set(c.execute("select symbol,meeting_date,purpose_hash,is_results from board_meetings where file_date=?",[d]).fetchall()); bad[0]+=a!=b; n[0]+=len(b)
    a={(r['symbol'],r['text_hash'],r['subcategory'],r['is_routine']) for r in N.parse_announcements(g('an'),subs)[0]}; b=set(c.execute("select symbol,text_hash,subcategory,is_routine from pr_announcements where file_date=?",[d]).fetchall()); bad[1]+=a!=b; n[1]+=len(b)
print('files differing (bm, an):',bad,'records compared',n)
