import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import csv
import platform
import numpy as np

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'rollout'
DEPLOY=ROOT
RESULTS=ROOT/'results/rollout12'
TEMPLATES=ROOT/'_templates'
FEATURE_TOOLS=Path(os.environ.get('GCN_FEATURE_TOOLS','/media/zkxu/OpenFOAM/xujialeWorkspace/OpenFOAM/xujiale-9/run/gcn_30cases/feature_tools/bin'))
PYTHON=os.environ.get('GCN_PYTHON',sys.executable)
MESSINGER_PYTHON=os.environ.get('MESSINGER_PYTHON','/media/zkxu/OpenFOAM/xujialeWorkspace/OpenFOAM/xujiale-9/run-1/icing-30/_batch/python-env/bin/python3')
NAMES=['state%d'%i for i in range(1,10)]
COMMAND_TIMINGS=[]
from case_data import conditions,derived_signature,DERIVED_INPUTS,field_path,read_field

def stamp():return dt.datetime.now().astimezone().isoformat(timespec='seconds')

def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False))
    temporary.replace(path)

def run(command,cwd,label):
    require(not any(Path(str(x)).name in ['multiphaseEulerFoam','twoFluidAllrun','iceAllrun'] for x in command), 'Droplet CFD is disabled')
    log=cwd/('log.rolloutAuto.'+label)
    start=time.perf_counter()
    with log.open('wb') as stream:
        process=subprocess.run([str(x) for x in command],cwd=cwd,stdout=stream,stderr=subprocess.STDOUT)
    record=dict(label=label,wall_seconds=time.perf_counter()-start,command=[str(x) for x in command],exit_code=process.returncode,log=str(log))
    COMMAND_TIMINGS.append(record)
    if process.returncode:
        tail='\n'.join(log.read_text(errors='replace').splitlines()[-25:])
        raise RuntimeError(f'{label} failed; log: {log}\n{tail}')
    return record['wall_seconds']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(value, message):
    if not value:
        raise RuntimeError(message)

def validate_inputs(step):
    fields = step / 'potential/0'
    c = read_field(fields / 'C', 3)
    n = len(c)
    require(n > 1, 'Too few mesh cells')
    for name, width in [('U', 3), ('p', 1), ('grad(U)', 9), ('grad(p)', 3), ('yWall', 1)]:
        read_field(fields / name, width, n)
    np.testing.assert_allclose(read_field(fields / 'cellCentres', 3, n), c,
                               rtol=1e-5, atol=3e-8)
    i = read_field(fields / 'edgeI', integer=True)
    j = read_field(fields / 'edgeJ', integer=True)
    a = read_field(fields / 'edgeAngles').reshape(-1)
    d = read_field(fields / 'edgeDistances').reshape(-1)
    require(len(i) == len(j) == len(a) == len(d) > 0, 'Invalid edge lengths')
    require(min(i.min(), j.min()) >= 0 and max(i.max(), j.max()) < n, 'Invalid edge indices')
    require(np.isfinite(a).all() and np.isfinite(d).all() and (d >= 0).all(), 'Invalid edges')
    require((read_field(fields / 'yWall', 1, n) >= 0).all(), 'Invalid wall distance')
    return n, len(i)

def validate_result(output, model_sha):
    for name in ['1/UWater', '1/pWater', '1/alphaWater', '1/beta.water.csv',
                 'icing/messinger/beta.water.csv', 'icing/messinger/list_indices.dat',
                 'icing/moveDynamicMesh/constant/polyMesh/faces',
                 'icing/moveDynamicMesh/1/polyMesh/points', 'icing/log.checkMesh',
                 'constant/model.pt']:
        require((output / name).is_file(), 'Incomplete output: ' + str(output / name))
    require(sha(output / 'constant/model.pt') == model_sha, 'Existing result used a different model')
    norm = json.loads((DEPLOY / 'model/normalization_params.json').read_text())
    dictionary = (output / 'constant/gcnDeploymentDict').read_text()
    for key in ['mean_x', 'std_x', 'mean_edge', 'std_edge', 'mean_y', 'std_y']:
        match = re.search(r'\b' + key + r'\s*\(([^)]*)\)\s*;', dictionary)
        require(match is not None, 'Missing normalization entry: ' + key)
        np.testing.assert_allclose(np.fromstring(match.group(1), sep=' '), norm[key], rtol=1e-14, atol=1e-16)
    text = (output / 'icing/log.checkMesh').read_text(errors='replace')
    if 'Mesh OK.' not in text or 'Failed ' in text:
        from mesh_quality import assess
        quality=assess(output/'icing/moveDynamicMesh',output/'icing/log.checkMesh')
        require(quality['classification']=='TRANSIENT_INTERIOR_QUALITY_WARNING','Moved mesh failed qualification')
        require(json.loads((output/'icing/mesh_quality.json').read_text())==quality,'Moved-boundary quality record changed')
    require(sha(output / '1/beta.water.csv') == sha(output / 'icing/messinger/beta.water.csv'),
            'Messinger input does not match GCN beta')
    beta = np.loadtxt(output / '1/beta.water.csv', delimiter=',', skiprows=1, ndmin=2)
    h = np.loadtxt(output / 'icing/messinger/list_indices.dat', skiprows=1, ndmin=1)
    require(beta.shape[1] == 6 and len(h) == len(beta), 'Invalid wall output shape')
    require(np.isfinite(beta).all() and np.isfinite(h).all() and (h >= 0).all(), 'Invalid icing output')
    n=len(read_field(output/'0/C',3))
    read_field(output/'1/UWater',3,n);read_field(output/'1/pWater',1,n)
    alpha=read_field(output/'1/alphaWater',1,n)
    require((alpha>=0).all() and (alpha<=1).all(),'Predicted volume fraction outside [0,1]')
    require('GCN12_OK' in (output/'log.gcnFoam12').read_text(),'Native GCN did not finish')
    timing=json.loads((output/'inference_timing.json').read_text())
    require(timing['device']=='cpu' and timing['intraop_threads']==8,'Unexpected inference device/parallelism')
    require(timing['nodes']==n and timing['forward_seconds']>=0,'Invalid inference timing')
    return output / 'icing/moveDynamicMesh' 

def prepare_air(step, previous_motion):

    require(WORK.resolve() in step.resolve().parents and not step.is_symlink(), 'Unsafe work path')
    require(not any(p.is_symlink() for p in step.rglob('*')), 'Symlink inside work case')
    run(['bash', './Allclean'], step, 'clean')
    for sub in ['snappyHexMesh', 'potential', 'twoFluid', 'messingerIcing', 'moveDynamicMesh', 'extruAndSurfMesh']:
        for time in ['0', 'constant']:
            require(not (step / sub / time / 'polyMesh').exists(), 'Allclean left an old mesh')
    if previous_motion is not None:
        target = step / 'potential/constant/polyMesh'
        shutil.copytree(previous_motion / 'constant/polyMesh', target)
        shutil.copytree(previous_motion / '1/polyMesh', target, dirs_exist_ok=True)
        require(sha(target / 'points') == sha(previous_motion / '1/polyMesh/points'), 'Mesh transfer failed')
        write_json(step / 'rollout_mesh_source.json', {
            'previous_gcn_motion': str(previous_motion),
            'points_sha256': sha(target / 'points')})
        surface = step / 'extruAndSurfMesh'
        shutil.copytree(target, surface / 'constant/polyMesh')
        run(['surfaceMeshTriangulate', '-patches', '(walls)', 'walls.stl'], surface, 'surface')
        run(['surfaceTransformPoints', 'translate=(0 0 -0.2)', 'walls.stl', 'walls.stl'], surface, 'translate')
        run(['surfaceTransformPoints', 'scale=(1 1 20)', 'walls.stl', 'walls.stl'], surface, 'scale')
        shutil.copy2(surface / 'walls.stl', step / 'snappyHexMesh/constant/geometry/walls.stl')

    mesh_script = step / 'meshAllrun'
    text = mesh_script.read_text()
    text, count = re.subn(r'(?m)^(\s*\.\s+[^\n]*RunFunctions[^\n]*)$',
                         r'\1\nset -e', text, count=1)
    require(count == 1, 'Unrecognized meshAllrun; stop for inspection')
    mesh_script.write_text(text)
    run(['bash', './meshAllrun'], step, 'mesh')
    for name in ['U', 'p']:
        shutil.copy2(step / f'potential/0/{name}.org', step / f'potential/0/{name}')
    air = step / 'potential'
    run(['potentialFoam', '-writep'], air, 'potential')
    run(['checkMesh', '-time', '0'], air, 'airMeshCheck')
    check = (air / 'log.rolloutAuto.airMeshCheck').read_text(errors='replace')
    require('Mesh OK.' in check and 'Failed ' not in check, 'Air mesh failed checkMesh')
    if previous_motion is not None:
        quality_path=previous_motion.parent/'mesh_quality.json'
        if quality_path.is_file() and not json.loads(quality_path.read_text())['volume_mesh_passed']:
            write_json(previous_motion.parent/'remesh_validation.json',dict(
                passed=True,source_moved_points_sha256=sha(previous_motion/'1/polyMesh/points'),
                remeshed_air_case=str(air),check_mesh_log=str(air/'log.rolloutAuto.airMeshCheck'),
                method='unchanged next-step surface triangulation and meshAllrun; no flow solve on warned moved volume mesh',
                CFD_droplet_solver_used=False))
    for function in ['grad(U)', 'grad(p)', 'writeCellCentres']:
        run(['postProcess', '-time', '0', '-func', function], air, function.replace('/', '_'))
    for tool in ['gcnWallDist9', 'gcnNeighbourInfo9']:
        run([FEATURE_TOOLS / tool], air, tool)
    return validate_inputs(step)

def cache_features(step, cache):
    signature = derived_signature(step)
    if cache.exists():
        require(json.loads((cache / 'feature_manifest.json').read_text())['source_signature'] == signature,
                'Existing cache does not match current mesh; stop: ' + str(cache))
    else:
        cache.mkdir(parents=True)
        for name in DERIVED_INPUTS:
            shutil.copy2(field_path(step / 'potential/0' / name), cache / name)
        write_json(cache / 'feature_manifest.json', {
            'sample': f'{step.parent.name}/{step.name}', 'source_step': str(step),
            'source_signature': signature, 'source_C_order_checked': True,
            'method': 'OpenFOAM9_GCN_closed_loop'})

def environment():
    cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown')
    metadata=dict(recorded=stamp(),hostname=platform.node(),os=platform.platform(),cpu_model=cpu,
                  logical_cpu_count=os.cpu_count(),inference_device='CPU',intraop_threads=8,
                  concurrent_trajectories=1,openfoam_version=os.environ.get('WM_PROJECT_VERSION'),
                  python=sys.version,python_executable=PYTHON,messinger_python=MESSINGER_PYTHON,
                  OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'),MKL_NUM_THREADS=os.environ.get('MKL_NUM_THREADS'),
                  timing_clock='time.perf_counter / std::chrono::steady_clock; CPU forward is synchronous',
                  timing_notes={'forward':'CPU TorchScript forward only; excludes model load, input/output and CFD air/mesh work',
                                'native_process':'native program from process launch through exit, including library startup, preprocessing, model load, forward and output',
                                'step_wall':'copy/preparation, new air mesh and air solve, feature regeneration, GCN prediction, Messinger, moving mesh and checks',
                                'trajectory_wall':'all eleven consecutive GCN-driven icing increments; excludes training, compilation, validation preflight and Origin export'},
                  gpu_used_for_inference=False)
    for key,command in [('gpu_inventory',['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader']),
                        ('gcc',['gcc','--version'])]:
        result=subprocess.run(command,capture_output=True,text=True)
        metadata[key]=result.stdout.strip()
    import torch,torch_geometric
    metadata.update(torch=torch.__version__,pyg=torch_geometric.__version__,torch_cuda_build=torch.version.cuda)
    for relative in ['snappyHexMesh/system/decomposeParDict','twoFluid/system/decomposeParDict']:
        match=re.search(r'numberOfSubdomains\s+(\d+)\s*;', (TEMPLATES/'state1/0'/relative).read_text())
        metadata[relative]=int(match[1])
    metadata['droplet_mpi_subdomains_actually_used']=0
    write_json(ROOT/'results/timing_environment.json',metadata)
    return metadata

def export_timing_tables():
    records=[];cases=[]
    for name in NAMES:
        folder=RESULTS/name
        if not (folder/'trajectory_summary.json').is_file():continue
        case=json.loads((folder/'trajectory_summary.json').read_text())
        case_row={k:case[k] for k in ['case','steps','physical_ice_end_seconds','trajectory_wall_seconds','sum_step_wall_seconds','forward_seconds','native_prediction_process_seconds','model_loading_seconds','air_and_feature_command_seconds','icing_wall_seconds']}
        case_row['trajectory_wall_seconds_scope']=case.get('trajectory_wall_seconds_scope','fresh_continuous_controller_wall')
        case_row['completed_steps_reused']=case.get('completed_steps_reused',0)
        cases.append(case_row)
        for index in range(11):
            step=json.loads((folder/str(index)/'rollout_step.json').read_text())
            t=step['timing']
            records.append(dict(case=name,step=index,input_snapshot_time_s=step['input_snapshot_time_s'],physical_ice_end_seconds=step['cumulative_seconds'],
                                step_wall_seconds=t['step_wall_seconds'],forward_seconds=t['native']['forward_seconds'],
                                model_load_seconds=t['native']['model_load_seconds'],native_prediction_process_seconds=t['native_process_wall_seconds'],
                                air_and_feature_command_seconds=t['air_and_feature_command_seconds'],icing_wall_seconds=t['icing']['wall_seconds']))
    for filename,rows in [('timings_steps.csv',records),('timings_cases.csv',cases)]:
        if not rows:continue
        with (ROOT/'results'/filename).open('w',encoding='utf-8-sig',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+',choices=NAMES,default=NAMES)
    parser.add_argument('--continue-on-error',action='store_true')
    parser.add_argument('--skip-export',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('WM_PROJECT_VERSION')=='9','Source env.sh first')
    require(ROOT.resolve()==Path('/media/zkxu/OpenFOAM/xujialeWorkspace/OpenFOAM/xujiale-9/run-1/gcn-deploy-25'),'Unexpected deployment directory')
    require(json.loads((ROOT/'_audit/native_validation.json').read_text())['passed'],'Native/Python parity preflight must pass before rollout')
    lock=(ROOT/'_audit/rollout.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    environment()
    model_sha=sha(ROOT/'model/model.pt');norm_sha=sha(ROOT/'model/normalization_params.json')
    status_path=ROOT/'_audit/run_status.json'
    statuses=json.loads(status_path.read_text()) if status_path.exists() else {name:dict(state='READY') for name in NAMES}
    run_started=stamp();process_start=time.perf_counter()
    write_json(ROOT/'_audit/rollout_launch.json',dict(started=run_started,pid=os.getpid(),cases=args.cases,device='cpu',threads=8,concurrent_trajectories=1,model_sha256=model_sha,normalization_sha256=norm_sha))
    for name in args.cases:
        if statuses[name]['state']=='COMPLETE':
            for index in range(11):validate_result(RESULTS/name/str(index),model_sha)
            print('REUSE COMPLETE',name,flush=True);continue
        start=time.perf_counter();started=stamp()
        statuses[name]=dict(state='RUNNING',started=started,step=-1,phase='initialization');write_json(status_path,statuses)
        previous_motion=None;step_records=[];completed_steps_reused=0
        try:
            template=TEMPLATES/name/'0';base_conditions=conditions(template)
            for index in range(11):
                step_start=time.perf_counter();COMMAND_TIMINGS.clear()
                step=WORK/name/str(index);output=RESULTS/name/str(index);cache=WORK/'feature_cache'/name/str(index)
                statuses[name].update(step=index,phase='air_mesh_and_features');write_json(status_path,statuses)
                print(f'{stamp()} START {name}/{index}',flush=True)
                if not step.exists():
                    step.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copytree(template,step)
                    policy_path=ROOT/'numerical_overrides.json'
                    if policy_path.is_file():
                        policy=json.loads(policy_path.read_text())
                        override=policy.get(name+'/'+str(index))
                        if override is not None:
                            require(override['user_approved'] and name=='state4' and index==10,'Unapproved numerical override')
                            candidate=ROOT/override['relative_candidate']
                            require(sha(candidate)==override['candidate_sha256'],'Numerical override changed')
                            original=step/'messingerIcing/messinger/messingerIce.py'
                            require(sha(original)==override['original_sha256'],'Unexpected original thermal model')
                            shutil.copy2(candidate,original)
                            write_json(step/'temperature_solver_override.json',override)
                current=conditions(step)
                for key in ['V_inf','alpha_deg','T_inf','LWC','MVD','c','p_ref']:
                    require(np.isclose(current[key],base_conditions[key]),'Operating condition changed: '+key)
                config=json.loads((step/'messingerIcing/messinger/config.json').read_text())
                require(float(config['Delta_t'])==12.0,'Expected original twelve-second increments')
                if output.exists():
                    completed_steps_reused+=1
                    previous_motion=validate_result(output,model_sha)
                    record=json.loads((output/'rollout_step.json').read_text())
                    require(json.loads((cache/'feature_manifest.json').read_text())['source_signature']==derived_signature(step),'Completed input mesh changed')
                else:
                    require(not cache.exists(),'Unfinished cache exists; preserve the failed case before retry')
                    n,e=prepare_air(step,previous_motion)
                    cache_features(step,cache)
                    statuses[name]['phase']='gcn_prediction_and_icing';write_json(status_path,statuses)
                    run([PYTHON,ROOT/'run_predictions.py','--source',step,'--feature-cache',cache,'--model-dir',ROOT/'model','--output',output,'--icing','--messinger-python',MESSINGER_PYTHON],step,'predictionAndIcing')
                    previous_motion=validate_result(output,model_sha)
                    native=json.loads((output/'inference_timing.json').read_text())
                    native_process=json.loads((output/'prediction_process_timing.json').read_text())
                    icing=json.loads((output/'icing/icing_timing.json').read_text())
                    air=sum(r['wall_seconds'] for r in COMMAND_TIMINGS if r['label']!='predictionAndIcing')
                    record=dict(case=name,state=index,input_snapshot_time_s=index*12.0,cumulative_seconds=(index+1)*12.0,
                                output=str(output),moved_mesh=str(previous_motion/'1/polyMesh/points'),
                                model_sha256=model_sha,normalization_sha256=norm_sha,nodes=n,edges=e,
                                timing=dict(step_wall_seconds=time.perf_counter()-step_start,native=native,native_process_wall_seconds=native_process['wall_seconds'],icing=icing,
                                            air_and_feature_command_seconds=air,commands=list(COMMAND_TIMINGS)),
                                droplet_cfd_solver_used=False)
                    write_json(output/'rollout_step.json',record)
                require(sha(ROOT/'model/model.pt')==model_sha and sha(ROOT/'model/normalization_params.json')==norm_sha,'Frozen model/normalization changed')
                step_records.append(record)
                statuses[name].update(step=index,phase='completed_increment');write_json(status_path,statuses)
                print(f'{stamp()} DONE {name}/{index} ice_end={(index+1)*12}s',flush=True)
            boundary_validation_start=time.perf_counter()
            warnings=[]
            for index in range(11):
                icing=RESULTS/name/str(index)/'icing'
                quality_path=icing/'mesh_quality.json'
                if quality_path.is_file() and not json.loads(quality_path.read_text())['volume_mesh_passed']:
                    proof=icing/'remesh_validation.json'
                    if index==10 and not proof.is_file():
                        validation_step=WORK/'_final_boundary_validation'/name/'0'
                        require(not validation_step.exists(),'Final remesh validation fixture already exists')
                        validation_step.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copytree(template,validation_step)
                        prepare_air(validation_step,icing/'moveDynamicMesh')
                    proof_data=json.loads(proof.read_text())
                    require(proof_data['passed'] and proof_data['source_moved_points_sha256']==sha(icing/'moveDynamicMesh/1/polyMesh/points'),'A warned mesh was not followed by valid remeshing')
                    warnings.append(dict(step=index,classification='TRANSIENT_INTERIOR_QUALITY_WARNING',remesh_validation=str(proof)))
            boundary_validation_seconds=time.perf_counter()-boundary_validation_start
            attempt_wall_seconds=time.perf_counter()-start
            total=dict(case=name,steps=11,started=started,ended=stamp(),physical_ice_end_seconds=132.0,
                       transient_interior_mesh_warnings=warnings,
                       trajectory_wall_seconds=(sum(r['timing']['step_wall_seconds'] for r in step_records)+boundary_validation_seconds) if completed_steps_reused else attempt_wall_seconds,
                       trajectory_wall_seconds_scope='sum_measured_successful_steps_plus_boundary_validation' if completed_steps_reused else 'fresh_continuous_controller_wall',
                       completed_steps_reused=completed_steps_reused,controller_attempt_wall_seconds=attempt_wall_seconds,
                       sum_step_wall_seconds=sum(r['timing']['step_wall_seconds'] for r in step_records),
                       forward_seconds=sum(r['timing']['native']['forward_seconds'] for r in step_records),
                       native_prediction_process_seconds=sum(r['timing']['native_process_wall_seconds'] for r in step_records),
                       model_loading_seconds=sum(r['timing']['native']['model_load_seconds'] for r in step_records),
                       air_and_feature_command_seconds=sum(r['timing']['air_and_feature_command_seconds'] for r in step_records),
                       icing_wall_seconds=sum(r['timing']['icing']['wall_seconds'] for r in step_records),
                       model_sha256=model_sha,normalization_sha256=norm_sha,droplet_cfd_solver_used=False)
            write_json(RESULTS/name/'trajectory_summary.json',total)
            statuses[name].update(state='COMPLETE',ended=stamp(),phase='complete');write_json(status_path,statuses)
            export_timing_tables();print('CASE COMPLETE',name,flush=True)
        except Exception as exc:
            statuses[name].update(state='FAILED',ended=stamp(),message=repr(exc));write_json(status_path,statuses)
            print('CASE FAILED',name,repr(exc),flush=True)
            if not args.continue_on_error:raise
    complete=sum(s['state']=='COMPLETE' for s in statuses.values())
    result=dict(ended=stamp(),completed_cases=complete,statuses=statuses,controller_wall_seconds=time.perf_counter()-process_start,
                model_sha256=model_sha,normalization_sha256=norm_sha,droplet_cfd_solver_used=False)
    write_json(ROOT/'_audit/rollout_complete.json',result)
    require(complete==9,'Some trajectories did not finish; failed scenes are preserved')
    if not args.skip_export:
        export_start=time.perf_counter()
        subprocess.run([PYTHON,str(ROOT/'export_results.py')],cwd=ROOT,check=True)
        result['export_seconds']=time.perf_counter()-export_start
        write_json(ROOT/'_audit/rollout_complete.json',result)
    print('ALL NINE GCN ICING TRAJECTORIES COMPLETE',flush=True)

if __name__=='__main__':main()
