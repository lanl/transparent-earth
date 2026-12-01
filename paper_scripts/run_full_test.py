"""Reproduce paper outputs with full-test caches, one GPU workload at a time.

Run with uv run python paper_scripts/run_full_test.py. Reruns validate and reuse
caches through each paper entry point. Logs and resumable progress live in plots/.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
JOBS=('lithology_figure','benchmark_comparison','checkpoint_comparison','bathymetry_figure','modality_scores',
      'calibration','geothermal_figure','geothermal_ablations','stress_figure','context_comparison','data_inventory','other_numbers')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    p.add_argument('--only',nargs='+',choices=JOBS,default=list(JOBS))
    args=p.parse_args()
    output=ROOT/'plots/paper_full_test';output.mkdir(exist_ok=True,parents=True)
    status={name:dict(state="pending") for name in args.only}
    def save():
        tmp=output/'status.tmp'
        tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(output/'status.json')
    for name in args.only:
        if name == 'other_numbers':
            entry = 'make_numbers.py'
        elif name in ('benchmark_comparison','checkpoint_comparison','modality_scores','geothermal_ablations','data_inventory'):
            entry = 'make_table.py'
        else:
            entry = 'make_figure.py'
        script = ROOT/'paper_scripts'/name/entry
        command=[sys.executable,'-u',str(script)]
        if name != 'data_inventory':
            command.extend(['--devices',args.devices])
        status[name]=dict(state='running',started=datetime.now(timezone.utc).isoformat(),command=command)
        save();print(f'Starting {name}',flush=True)
        with (output/f'{name}.log').open('a') as stream:
            result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        status[name].update(state='complete' if result.returncode==0 else 'failed',
                            finished=datetime.now(timezone.utc).isoformat(),exit_code=result.returncode)
        save();print(f'{name}: {status[name]["state"]}',flush=True)
        # Continue independent outputs if one job fails. Failed jobs can be
        # retried with --only, retaining all validated chunks.
    if any(job['state']=='failed' for job in status.values()):
        raise SystemExit('Some outputs failed. See plots/paper_full_test/status.json and individual logs.')


if __name__=='__main__':main()
