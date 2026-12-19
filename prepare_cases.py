import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT
sys.path.insert(0, str(PROJECT))
from case_data import conditions, derived_signature, field_path, read_field, uniform, FEATURES, DERIVED_INPUTS

CONTROL = '''FoamFile { format ascii; class dictionary; object controlDict; }
application gcnFoam12;
startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1;
writeControl timeStep; writeInterval 1; purgeWrite 0;
writeFormat ascii; writePrecision 12; writeCompression off;
timeFormat general; timePrecision 6; runTimeModifiable false;
'''

def make_field(name, kind, dims, initial, patches):
    return f'''FoamFile {{ format ascii; class {kind}; object {name}; }}
dimensions [{dims}];
internalField uniform {initial};
boundaryField
{{
{patches}
}}
'''

def prepare(source, output, feature_cache=None, model_dir=None):
    import numpy as np
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    results = (ROOT / 'results').resolve()
    if output == results or results not in output.parents:
        raise ValueError('Output must be a NEW case inside ' + str(results))
    if output.exists():
        raise FileExistsError('Output already exists: ' + str(output))
    model_dir = Path(model_dir or ROOT / 'model').resolve(strict=True)
    cache = Path(feature_cache or PROJECT / 'feature_cache' / source.parent.name / source.name).resolve(strict=True)
    cfg = conditions(source)
    norm = json.loads((model_dir / 'normalization_params.json').read_text())
    if norm['input_features'] != FEATURES or norm['node_feature_dim'] != 12:
        raise ValueError('Model feature order must match the 12-input training code')
    for key, size in [('mean_x', 12), ('std_x', 12), ('mean_edge', 2), ('std_edge', 2), ('mean_y', 4), ('std_y', 4)]:
        values = np.asarray(norm[key])
        if values.shape != (size,) or not np.isfinite(values).all() or (key.startswith('std_') and not (values > 0).all()):
            raise ValueError('Invalid model statistics: ' + key)
    if not (model_dir / 'model.pt').is_file():
        raise FileNotFoundError(model_dir / 'model.pt')
    manifest = json.loads((cache / 'feature_manifest.json').read_text())
    if manifest['source_signature'] != derived_signature(source):
        raise ValueError('Feature cache does not match this mesh/freestream; regenerate it with the existing training feature tools')
    inputs = source / 'potential/0'
    n = len(read_field(inputs / 'C', 3))
    if n < 2:
        raise ValueError('At least two cells are required')
    for name, components in [('U', 3), ('p', 1), ('grad(U)', 9), ('grad(p)', 3)]:
        read_field(inputs / name, components, n)
    if (read_field(cache / 'yWall', 1, n) < 0).any():
        raise ValueError('Negative wall distance')
    ei = read_field(cache / 'edgeI', integer=True)
    ej = read_field(cache / 'edgeJ', integer=True)
    angles = read_field(cache / 'edgeAngles').reshape(-1)
    distances = read_field(cache / 'edgeDistances').reshape(-1)
    if not (len(ei) == len(ej) == len(angles) == len(distances)) or len(ei) == 0:
        raise ValueError('Inconsistent edge lists')
    if min(ei.min(), ej.min()) < 0 or max(ei.max(), ej.max()) >= n or (distances < 0).any():
        raise ValueError('Invalid edge indices/distances')
    velocity = uniform(inputs / 'U.org', 3)
    alpha = uniform(source / 'twoFluid/0/alpha.water')
    thermo = (source / 'twoFluid/constant/thermophysicalProperties.water').read_text()
    rho = float(re.search(r'\brho\s+([\d.eE+\-]+)\s*;', thermo).group(1))
    if not np.isfinite(rho) or rho <= 0 or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('Invalid initial water fraction/density')
    expected_alpha = cfg['LWC'] * 1e-3 / rho
    inherited_baseline = (np.isclose(alpha, 5e-7, rtol=0, atol=1e-16)
                          and np.isclose(rho, 998.0, rtol=0, atol=1e-10)
                          and np.isclose(cfg['LWC'], 0.5, rtol=0, atol=1e-12))
    if abs(alpha - expected_alpha) >= 1e-12 and not inherited_baseline:
        raise ValueError('Initial water fraction does not match LWC/water density')
    preparation_metadata = dict(
        source=str(source), inlet_alpha_water=alpha, water_density_kg_m3=rho,
        nominal_LWC_g_m3=cfg['LWC'], effective_LWC_g_m3=alpha*rho*1000,
        relative_LWC_difference=(alpha*rho*1000-cfg['LWC'])/cfg['LWC'],
        compatibility='preserved verified training/CFD baseline' if inherited_baseline else 'LWC/density consistent',
        inlet_and_beta_denominator_unchanged=True, node_input_features=FEATURES,
        global_input_features=[], normalization_refitted=False)
    for name in ['fvSchemes', 'fvSolution']:
        if not (source / 'potential/system' / name).is_file():
            raise FileNotFoundError(source / 'potential/system' / name)
    for sub in ['0', 'constant', 'system']:
        (output / sub).mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / 'potential/constant/polyMesh', output / 'constant/polyMesh')
    if (inputs / 'polyMesh').is_dir():
        shutil.copytree(inputs / 'polyMesh', output / '0/polyMesh')
    for name in ['fvSchemes', 'fvSolution']:
        shutil.copy2(source / 'potential/system' / name, output / 'system' / name)
    (output / 'system/controlDict').write_text(CONTROL)
    for name in ['U', 'p', 'grad(U)', 'grad(p)', 'C', 'U.org', 'p.org'] + DERIVED_INPUTS:
        original = field_path((cache if name in DERIVED_INPUTS else inputs) / name)
        shutil.copy2(original, output / '0' / original.name)
    shutil.copy2(model_dir / 'model.pt', output / 'constant/model.pt')
    vp, ap, pp = [], [], []
    for patch in ['inlet', 'outlet', 'topAndBottom', 'walls', 'front', 'back']:
        if patch in ['front', 'back']:
            v = a = p = 'type empty;'
        elif patch == 'inlet':
            v = a = 'type fixedValue; value $internalField;'
            p = 'type zeroGradient;'
        elif patch == 'walls':
            v = 'type inletOutlet; phi phiWater; inletValue uniform (0 0 0); value uniform (0 0 0);'
            a = 'type inletOutlet; phi phiWater; inletValue uniform 0; value uniform 0;'
            p = 'type zeroGradient;'
        else:
            v = 'type pressureInletOutletVelocity; phi phiWater; value $internalField;'
            a = 'type inletOutlet; phi phiWater; inletValue $internalField; value $internalField;'
            p = 'type fixedValue; value $internalField;' if patch == 'outlet' else 'type zeroGradient;'
        vp.append(f'{patch} {{ {v} }}')
        ap.append(f'{patch} {{ {a} }}')
        pp.append(f'{patch} {{ {p} }}')
    u = '(' + ' '.join(format(v, '.17g') for v in velocity) + ')'
    (output / '0/UWater').write_text(make_field('UWater', 'volVectorField', '0 1 -1 0 0 0 0', u, '\n'.join(vp)))
    (output / '0/alphaWater').write_text(make_field('alphaWater', 'volScalarField', '0 0 0 0 0 0 0', format(alpha, '.17g'), '\n'.join(ap)))
    (output / '0/pWater').write_text(make_field('pWater', 'volScalarField', '1 -1 -2 0 0 0 0', format(cfg['p_ref'], '.17g'), '\n'.join(pp)))
    dictionary = 'FoamFile { format ascii; class dictionary; object gcnDeploymentDict; }\n'
    dictionary += 'input_features (' + ' '.join(FEATURES) + ');\n'
    for key in ['mean_x', 'std_x', 'mean_edge', 'std_edge', 'mean_y', 'std_y']:
        dictionary += key + ' (' + ' '.join(format(v, '.17g') for v in norm[key]) + ');\n'
    for key in ['V_inf', 'alpha_deg', 'T_inf', 'LWC', 'MVD', 'c', 'p_ref']:
        dictionary += f'{key} {cfg[key]:.17g};\n'
    dictionary += 'numThreads 8;\n'
    (output / 'constant/gcnDeploymentDict').write_text(dictionary)
    (output / 'preparation_metadata.json').write_text(json.dumps(preparation_metadata, indent=2))
    (output / 'case.foam').touch()
    print(f'Prepared: {output} ({n} cells, {len(ei)} edges)', flush=True)
    return output

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path, help='One icing state containing potential/0 and the original icing configuration')
    p.add_argument('--output', required=True, type=Path, help='New directory inside deployment/results')
    p.add_argument('--feature-cache', type=Path)
    p.add_argument('--model-dir', type=Path)
    a = p.parse_args()
    prepare(a.source, a.output, a.feature_cache, a.model_dir)

if __name__ == '__main__':
    main()
