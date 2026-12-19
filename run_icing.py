import argparse
import os
import re
import shutil
import subprocess
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMPAT = '''import os,runpy,numpy as np
os.environ['MPLBACKEND']='Agg'
if not hasattr(np,'trapezoid'):
    np.trapezoid=np.trapz
runpy.run_path('messingerIce.py',run_name='__main__')
'''

def run(command, cwd, log):
    started=time.perf_counter()
    with Path(log).open('wb') as f:
        result = subprocess.run([str(v) for v in command], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, MPLBACKEND='Agg'))
    if result.returncode:
        raise RuntimeError('Command failed; inspect ' + str(log))
    return time.perf_counter()-started

def run_icing(source, case, python='/usr/bin/python3'):
    import numpy as np
    started=time.perf_counter()
    durations={}
    source, case = Path(source).resolve(strict=True), Path(case).resolve(strict=True)
    if (ROOT / 'results').resolve() not in case.parents:
        raise ValueError('Case must be inside deployment/results')
    original = source / 'messingerIcing/messinger'
    beta = case / '1/beta.water.csv'
    if not beta.is_file():
        raise FileNotFoundError(beta)
    work = case / 'icing'
    if work.exists():
        raise FileExistsError('Icing output already exists: ' + str(work))
    work.mkdir()
    messinger = work / 'messinger'
    messinger.mkdir()
    for name in ['messingerIce.py', 'config.json', 'input']:
        shutil.copy2(original / name, messinger / name)
    shutil.copy2(beta, messinger / 'beta.water.csv')
    (messinger / 'run_messinger.py').write_text(COMPAT)
    durations['messinger_seconds']=run([python, 'run_messinger.py'], messinger, work / 'log.messinger')
    height = np.loadtxt(messinger / 'list_indices.dat', skiprows=1)
    faces = np.loadtxt(beta, delimiter=',', skiprows=1)
    if height.shape != (len(faces),) or not np.isfinite(height).all() or (height < 0).any():
        raise ValueError('Invalid Messinger wall-face thickness')
    shutil.copy2(messinger / 'list_indices.dat', case / '0/list_indices.dat')
    durations['face_to_point_displacement_seconds']=run([ROOT / 'bin/gcnWallPointDisplacement12', '-case', case], case, work / 'log.pointDisplacement')
    motion = work / 'moveDynamicMesh'
    for sub in ['0', 'constant', 'system']:
        (motion / sub).mkdir(parents=True, exist_ok=True)
    shutil.copytree(case / 'constant/polyMesh', motion / 'constant/polyMesh')
    if (case / '0/polyMesh').is_dir():
        shutil.copytree(case / '0/polyMesh', motion / '0/polyMesh')
    shutil.copy2(source / 'moveDynamicMesh/constant/dynamicMeshDict', motion / 'constant/dynamicMeshDict')
    for name in ['fvSchemes', 'fvSolution']:
        shutil.copy2(source / 'moveDynamicMesh/system' / name, motion / 'system' / name)
    control = (source / 'moveDynamicMesh/system/controlDict').read_text()
    control = re.sub(r'\bwritePrecision\s+\d+\s*;', 'writePrecision 12;', control)
    (motion / 'system/controlDict').write_text(control)
    shutil.copy2(case / '0/pointDisplacement', motion / '0/pointDisplacement')
    durations['mesh_motion_seconds']=run(['moveDynamicMesh', '-case', motion], motion, work / 'log.moveDynamicMesh')
    if not (motion / '1/polyMesh/points').is_file():
        raise RuntimeError('Expected mesh coordinates at ' + str(motion / '1/polyMesh/points'))
    durations['moved_mesh_check_seconds']=run(['checkMesh', '-case', motion, '-latestTime'], motion, work / 'log.checkMesh')
    from mesh_quality import assess, save
    quality=assess(motion,work/'log.checkMesh')
    save(work/'mesh_quality.json',quality)
    if not quality['volume_mesh_passed']:
        print('TRANSIENT INTERIOR MESH QUALITY WARNING: boundary transfer only; a validated new mesh is mandatory before the next flow solve.',flush=True)
    durations['wall_seconds']=time.perf_counter()-started
    durations['scope']='Messinger, face-to-point displacement, moving mesh, mesh check and related file preparation'
    (work/'icing_timing.json').write_text(json.dumps(durations,indent=2))
    print('Icing increment saved: ' + str(work), flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--case', required=True, type=Path)
    p.add_argument('--messinger-python', default='/usr/bin/python3')
    a = p.parse_args()
    run_icing(a.source, a.case, a.messinger_python)

if __name__ == '__main__':
    main()
