from pathlib import Path
import sys,os,subprocess
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
for folder,script,extra in [('Two_scale','reproduce_tables',[]),('New_checks','decision',['../Two_scale']),('New_checks','crosscheck',['../Two_scale']),('New_checks','summarize',['../Two_scale']),('Table7_MFMC','rebuild',[]),('Frame_checks','verify32',[])]:
 print(folder,script,flush=True)
 subprocess.run([sys.executable,script+'.py',*extra],cwd=Path(__file__).resolve().parent/folder,check=True)
print('All grouped comparisons completed.')
