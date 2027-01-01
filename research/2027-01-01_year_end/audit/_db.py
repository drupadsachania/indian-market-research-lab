import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='2'
import ctypes
_k=ctypes.WinDLL('kernel32'); _k.GetCurrentProcess.restype=ctypes.c_void_p; _k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32]; _k.SetPriorityClass(_k.GetCurrentProcess(),0x40)  # Idle
import duckdb
DB="C:/Users/Drupad/AppData/Local/Temp/claude/s/195818588389/scratchpad/frozen.duckdb"
def con(): return duckdb.connect(DB,read_only=True,config={'threads':2,'memory_limit':'1GB'})
