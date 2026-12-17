"""Fail closed on common accidental secrets, private paths and binary outputs.

This lightweight audit is not a substitute for manual review or a full secret
scanner. It prints paths/line numbers, never matched values.
"""
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
PATTERNS={
    'token':re.compile(r'\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})'),
    'private-key':re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    'machine-path':re.compile(r'/(?:pfs|Users|home|root)/'),
    'private-identity':re.compile(r'yangyuanming|\.baidubce\.com|AIHC_JOB_NAME|BCE_SECRET_ACCESS_KEY',re.I),
}
issues=[]
files=0
total=0
for path in ROOT.rglob('*'):
    if '.git' in path.parts or '__pycache__' in path.parts:
        continue
    if path.is_symlink():
        issues.append((str(path.relative_to(ROOT)),'symlink'))
        continue
    if not path.is_file():
        continue
    files+=1
    total+=path.stat().st_size
    if path.stat().st_size>5*1024*1024 or path.suffix in ('.safetensors','.pth','.pt','.bin','.ckpt','.log'):
        issues.append((str(path.relative_to(ROOT)),'binary-or-large-output'))
        continue
    rel=path.relative_to(ROOT)
    if rel.parts and rel.parts[0]=='assets' and path.suffix.lower() in ('.png','.jpg','.jpeg','.webp','.svg') and path.stat().st_size<=2*1024*1024:
        continue
    try:
        text=path.read_text()
    except UnicodeDecodeError:
        issues.append((str(rel),'non-text-file'))
        continue
    # Pattern definitions themselves are not sensitive content.
    if path.resolve()==Path(__file__).resolve():
        continue
    for number,line in enumerate(text.splitlines(),1):
        for kind,pattern in PATTERNS.items():
            if pattern.search(line):
                issues.append((str(path.relative_to(ROOT)),f'{kind}:line{number}'))
for path,kind in issues:
    print(path,kind)
print(f'AUDIT files={files} bytes={total} findings={len(issues)}')
sys.exit(bool(issues))
