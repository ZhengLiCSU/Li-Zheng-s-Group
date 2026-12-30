"""Check integrity of this package or the optional per-input archive."""
from pathlib import Path
import sys,hashlib
root=(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).resolve().parent).resolve()
index=(root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
for line in index:
    code,name=line.split('  ',1)
    p=(root/name).resolve()
    if root not in p.parents: raise ValueError(name)
    check=hashlib.sha256()
    with p.open('rb')as f:
        for data in iter(lambda:f.read(1048576),b''):check.update(data)
    if code!=check.hexdigest():raise ValueError(name)
print(len(index),'files verified')

