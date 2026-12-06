"""Verify exported evidence hashes and reject credential-like strings."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args();root=args.directory
    manifest=json.loads((root/'manifest.json').read_text())
    checked=0
    for run in manifest['runs']:
        parts=run['archive_parts']
        if len(parts)!=1:raise ValueError('Concatenate split parts before verification')
        with zipfile.ZipFile(root/'archives'/parts[0]) as archive:
            for name in archive.namelist():
                data=archive.read(name)
                record=manifest['files'][run['run']+'/'+name]
                if hashlib.sha256(data).hexdigest()!=record['exported_sha256']:
                    raise ValueError('Hash mismatch: '+run['run']+'/'+name)
                if re.search(rb'sk-(?:or-v1-|proj-)[A-Za-z0-9_-]{16,}',data):
                    raise ValueError('Credential-like token found; do not publish')
                checked+=1
    if checked!=len(manifest['files']):raise ValueError('Incomplete archive coverage')
    print(json.dumps(dict(verified=True,runs=len(manifest['runs']),files=checked)))

if __name__=='__main__':main()
