import argparse
import subprocess
import json
import time
from pathlib import Path
from prepare_cases import ROOT, prepare

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--feature-cache', type=Path)
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--icing', action='store_true', help='Also run the original Messinger and mesh motion for one increment')
    p.add_argument('--messinger-python', default='/usr/bin/python3')
    a = p.parse_args()
    case = prepare(a.source, a.output, a.feature_cache, a.model_dir)
    log = case / 'log.gcnFoam12'
    prediction_started=time.perf_counter()
    with log.open('wb') as f:
        result = subprocess.run([str(ROOT / 'bin/gcnFoam12'), '-case', str(case)], cwd=case, stdout=f, stderr=subprocess.STDOUT)
    (case / 'prediction_process_timing.json').write_text(json.dumps({
        'wall_seconds':time.perf_counter()-prediction_started,
        'scope':'native process including dynamic-library startup, mesh/field input, model loading, forward inference, inverse scaling and output writing',
        'device':'cpu','intraop_threads':8,'exit_code':result.returncode},indent=2))
    if result.returncode:
        raise RuntimeError('Prediction failed; inspect ' + str(log))
    for name in ['UWater', 'pWater', 'alphaWater', 'beta.water.csv']:
        if not (case / '1' / name).is_file():
            raise RuntimeError('Missing prediction output: ' + name)
    print('Prediction saved: ' + str(case / '1'), flush=True)
    if a.icing:
        from run_icing import run_icing
        run_icing(a.source, case, a.messinger_python)

if __name__ == '__main__':
    main()
