"""Export local experiment evidence without credentials or runtime dependencies."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from resume_matrix import completed

EXCLUDED={'upstream-inspection-20261117','spot-2.16.3-packages',
          'gold-datasets-1117-v1','pan-prompt-source-1118-v1'}
EXTENSIONS={'.json','.jsonl','.csv','.md','.txt','.py','.toml','.yaml','.yml',
            '.log','.png','.svg','.pdf','.sh','.ps1','.tex'}

def digest(value):return hashlib.sha256(value).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--env-file',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'archives').mkdir();(out/'readable').mkdir()
    secrets=[]
    if args.env_file.exists():
        for line in args.env_file.read_text(encoding='utf-8-sig').splitlines():
            key,sep,value=line.strip().partition('=')
            value=value.strip().strip('\"\'')
            if sep and any(x in key.upper() for x in ('KEY','SECRET','TOKEN')) and len(value)>12:
                secrets.append(value.encode())
    def sanitize(raw):
        value=raw
        for secret in secrets:value=value.replace(secret,b'[REDACTED_API_KEY]')
        value=re.sub(rb'sk-or-v1-[A-Za-z0-9_-]{16,}',b'[REDACTED_API_KEY]',value)
        value=re.sub(rb'user_[A-Za-z0-9]{16,}',b'[REDACTED_PROVIDER_USER_ID]',value)
        return value
    manifest=dict(exported_at=datetime.now(timezone.utc).isoformat(),
        description='Sanitized evidence snapshot; originals unchanged. Provider user IDs and API credentials redacted.',
        omitted_bulk_downloads=sorted(EXCLUDED),runs=[],files={})
    runs=ROOT/'runs'
    for source in sorted(runs.iterdir()):
        if not source.is_dir() or source.name in EXCLUDED:continue
        candidates=[p for p in source.rglob('*') if p.is_file() and
            not any(x in p.parts for x in ('.git','__pycache__','.venv')) and
            (p.suffix.lower() in EXTENSIONS or p.name in ('LICENSE','LICENSE.txt')) and
            not p.name.startswith('.env')]
        if not candidates:continue
        archive=out/'archives'/(source.name+'.zip')
        changed=0
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for path in sorted(candidates):
                raw=path.read_bytes()
                # Binary figures are preserved; credentials only occur in text.
                value=raw if path.suffix.lower() in ('.png','.pdf') else sanitize(raw)
                if any(secret in value for secret in secrets):raise ValueError('Credential scan failed')
                name=path.relative_to(source).as_posix()
                z.writestr(name,value)
                changed+=int(value!=raw)
                manifest['files'][source.name+'/'+name]=dict(source_sha256=digest(raw),
                    exported_sha256=digest(value),bytes=len(value),sanitized=value!=raw)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise ValueError('Archive integrity failure')
        if archive.stat().st_size>45*1024**2:
            raw=archive.read_bytes();parts=[]
            for index,start in enumerate(range(0,len(raw),40*1024**2),1):
                part=archive.with_name(archive.name+f'.part{index:02d}')
                part.write_bytes(raw[start:start+40*1024**2]);parts.append(part.name)
            archive.unlink() # Only the newly created, verified export archive.
        else:parts=[archive.name]
        manifest['runs'].append(dict(run=source.name,files=len(candidates),sanitized_files=changed,
            archive_parts=parts,compressed_bytes=sum((out/'archives'/p).stat().st_size for p in parts)))
        print(source.name,len(candidates),flush=True)
    # Readable copies of the main pilot and frozen prompt bundle.
    for name in ['gpt4o-pilot-1118-v1','gpt4o-frozen-1118-v1']:
        source=runs/name
        for path in source.rglob('*'):
            if path.is_file() and path.suffix in EXTENSIONS and '__pycache__' not in path.parts:
                target=out/'readable'/name/path.relative_to(source)
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(sanitize(path.read_bytes()))
    # Keep manifests of bulk third-party datasets instead of republishing downloads.
    for name in EXCLUDED:
        for path in (runs/name).glob('*manifest*.json'):
            target=out/'readable'/'external-source-manifests'/name/path.name
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(sanitize(path.read_bytes()))
    summaries=[]
    for label,state in [('completed_nvidia','w-1106-085330'),('incomplete_cohere_dots','cds-1120-v1')]:
        value=json.loads((runs/state/'status.json').read_text())
        groups=defaultdict(list)
        for key,entry in completed([Path(p) for p in value['roots']]).items():
            if label=='completed_nvidia' and key[0] not in (
                    'nvidia/nemotron-3-ultra-550b-a55b:free','nvidia/nemotron-3.5-super-vl:free'):continue
            groups[(key[0],key[2])].append(entry['row'])
        for (model,method),rows in sorted(groups.items()):
            formulas=[r for r in rows if r['reference_ltl']]
            rejection=[r for r in rows if not r['reference_ltl']]
            summaries.append(dict(study=label,model=model,method=method,measured=len(rows),scheduled=360,
                formula_expected=len(formulas),reference_matches=sum(r['assessment']['score']=='Correct' for r in formulas),
                syntax_valid=sum(bool(r['assessment']['syntax_valid']) for r in formulas),
                rejection_expected=len(rejection),correct_rejection=sum(r['assessment']['score']=='Correct' for r in rejection),
                inputs_repaired=sum(r['repair_attempts']>0 for r in rows),
                mean_latency_seconds=statistics.mean(r['latency_seconds'] for r in rows)))
    with (out/'ctf_results.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    (out/'ctf_results.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('COMPLETE',len(manifest['runs']),'runs',len(manifest['files']),'files',flush=True)

if __name__=='__main__':main()
