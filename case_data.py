from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

LOCAL_FEATURES = [
    'Ux', 'Uy', 'p', 'gradxUx', 'gradyUx', 'gradxUy', 'gradyUy',
    'gradxp', 'gradyp', 'yWall', 'x', 'y',
]
CONDITION_FIELDS = ['V_inf', 'alpha_deg', 'T_inf', 'LWC', 'MVD']
GLOBAL_FEATURES = []
FEATURES = LOCAL_FEATURES.copy()
REQUIRED_INPUTS = ['U', 'p', 'grad(U)', 'grad(p)', 'C', 'yWall',
                   'edgeI', 'edgeJ', 'edgeAngles', 'edgeDistances']
NUM = r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?'
DERIVED_INPUTS = ['yWall', 'edgeI', 'edgeJ', 'edgeAngles', 'edgeDistances']

def derived_signature(step):

    step = Path(step)
    relative_paths = ['potential/0/U.org', 'potential/0/C', 'potential/system/fvSchemes']
    relative_paths += ['potential/constant/polyMesh/' + name
                       for name in ['points', 'faces', 'owner', 'neighbour', 'boundary']]
    relative_paths += ['potential/0/polyMesh/' + name
                       for name in ['points', 'faces', 'owner', 'neighbour', 'boundary']
                       if (step / 'potential/0/polyMesh' / name).is_file()
                       or Path(str(step / 'potential/0/polyMesh' / name) + '.gz').is_file()]
    signature = {}
    for name in relative_paths:
        path = field_path(step / name)
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        signature[name] = digest.hexdigest()
    return signature

def sample_field(sample, name):
    base = sample.get('derived_dir') if name in DERIVED_INPUTS else None
    return Path(base or sample['input_dir']) / name

def field_path(path):
    path = Path(path)
    if path.is_file():
        return path
    compressed = Path(str(path) + '.gz')
    if compressed.is_file():
        return compressed
    raise FileNotFoundError(str(path))

def text(path, header_only=False):
    path = field_path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as handle:
        raw = handle.read(16384) if header_only else handle.read()
    return raw.decode('latin-1')

def no_comments(value):
    return re.sub(r'/\*.*?\*/|//[^\n]*', '', value, flags=re.S)

def header(path):
    value = no_comments(text(path, header_only=True))
    result = {}
    for key in ('format', 'class', 'arch', 'dimensions'):
        match = re.search(r'\b' + key + r'\s+([^;]+);', value)
        result[key] = match.group(1).strip().strip('"') if match else None
    match = re.search(r'internalField\s+nonuniform\s+\S+\s+(\d+)\s*\(', value)
    result['count'] = int(match.group(1)) if match else None
    if result['count'] is None and 'List' in (result['class'] or ''):
        match = re.search(r'^\s*(\d+)\s*\(', value, flags=re.M)
        result['count'] = int(match.group(1)) if match else None
    result['path'] = str(field_path(path))
    return result

def uniform(path, components=1):
    value = no_comments(text(path, header_only=True))
    match = re.search(r'internalField\s+uniform\s+([^;]+);', value)
    if not match:
        raise ValueError(f'{path}: expected a uniform internalField')
    payload = match.group(1).replace('(', ' ').replace(')', ' ')
    tokens = payload.split()
    if len(tokens) != components or any(not re.fullmatch(NUM, x) for x in tokens):
        raise ValueError(f'{path}: invalid uniform field {match.group(1)!r}')
    result = [float(x) for x in tokens]
    if not all(math.isfinite(x) for x in result):
        raise ValueError(f'{path}: nonfinite uniform field')
    return result[0] if components == 1 else result

def read_field(path, components=1, count=None, integer=False):

    import numpy as np
    value = no_comments(text(path))
    mode = re.search(r'\bformat\s+(\w+)\s*;', value)
    uniform_match = re.search(r'internalField\s+uniform\s+([^;]+);', value)
    if uniform_match:
        if count is None:
            raise ValueError(f'{path}: cell count required for a uniform field')
        v = uniform(path, components)
        result = np.broadcast_to(np.asarray(v).reshape(1, components), (count, components)).copy()
    else:
        if mode and mode.group(1) != 'ascii':
            raise ValueError(f'{path}: binary nonuniform field; convert a separate training copy to ascii first')
        start = re.search(r'internalField\s+nonuniform\s+\S+\s+(\d+)\s*\(', value)
        if start is None and not re.search(r'\binternalField\b', value):
            start = re.search(r'^\s*(\d+)\s*\(', value, flags=re.M)
        if start is None:
            raise ValueError(f'{path}: missing counted internal list')
        declared = int(start.group(1))

        pos, depth = start.end(), 1
        end = pos
        while end < len(value) and depth:
            if value[end] == '(':
                depth += 1
            elif value[end] == ')':
                depth -= 1
            end += 1
        if depth:
            raise ValueError(f'{path}: unterminated field list')
        payload = value[pos:end - 1].replace('(', ' ').replace(')', ' ')

        if re.sub(NUM + r'|\s+', '', payload):
            raise ValueError(f'{path}: invalid numeric payload')
        result = np.fromstring(payload, sep=' ', dtype=np.float64)
        if result.size != declared * components:
            raise ValueError(f'{path}: expected {declared} x {components}, got {result.size} numbers')
        if count is not None and declared != count:
            raise ValueError(f'{path}: expected {count} cells, found {declared}')
        result = result.reshape(declared, components)
    if not np.isfinite(result).all():
        raise ValueError(f'{path}: contains NaN or infinity')
    if integer:
        if not np.equal(result, np.floor(result)).all():
            raise ValueError(f'{path}: noninteger edge indices')
        return result.astype(np.int64).reshape(-1)
    return result

def numeric_dirs(directory):
    result = []
    for path in Path(directory).iterdir():
        if not path.is_dir():
            continue
        try:
            number = Decimal(path.name)
        except InvalidOperation:
            continue
        if number.is_finite():
            result.append((number, path))
    result.sort(key=lambda pair: (pair[0], pair[1].name))
    return result

def latest_time(directory):
    items = numeric_dirs(directory)
    if not items:
        raise ValueError(f'{directory}: no reconstructed numeric time directories')

    if len(items) > 1 and items[-1][0] == items[-2][0]:
        raise ValueError(f'{directory}: duplicate latest time directory spellings')
    return items[-1][1]

def conditions(step):
    step = Path(step)
    config_path = step / 'messingerIcing/messinger/config.json'
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    velocity = uniform(step / 'potential/0/U.org', 3)
    speed = math.sqrt(sum(x * x for x in velocity))
    if speed <= 0 or abs(velocity[2]) > 1e-5 * speed:
        raise ValueError(f'{step}: expected positive, two-dimensional freestream velocity')
    angle = math.degrees(math.atan2(velocity[1], velocity[0]))
    values = {'V_inf': speed, 'alpha_deg': angle}
    for key in ('T_inf', 'LWC', 'MVD', 'c'):
        if key not in config:
            raise ValueError(f'{config_path}: missing {key}')
        values[key] = float(config[key])
    if not all(math.isfinite(x) for x in values.values()):
        raise ValueError(f'{config_path}: nonfinite conditions')
    if any(values[key] <= 0 for key in ('V_inf', 'T_inf', 'LWC', 'MVD', 'c')):
        raise ValueError(f'{config_path}: nonpositive physical parameter')
    if 'V_inf' not in config or not math.isclose(float(config['V_inf']), speed, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError(f'{step}: config V_inf and U.org magnitude do not agree')
    values['p_ref'] = uniform(step / 'potential/0/p.org')
    values['config_path'] = str(config_path)

    phase_path = step / 'twoFluid/constant/phaseProperties'
    values['cfd_mvd_verified'] = False
    if phase_path.is_file():
        phase = no_comments(phase_path.read_text(encoding='utf-8'))
        match = re.search(r'\bwater\s*\{', phase)
        if match:
            pos, depth, end = match.end(), 1, match.end()
            while end < len(phase) and depth:
                depth += (phase[end] == '{') - (phase[end] == '}')
                end += 1
            water = phase[pos:end - 1]
            if re.search(r'\bdiameterModel\s+constant\s*;', water):
                diameter = re.search(r'\bd\s+(' + NUM + r')\s*;', water)
                if diameter is None:
                    raise ValueError(f'{phase_path}: constant water diameter not found')
                actual_mvd = float(diameter.group(1)) * 1e6
                if not math.isclose(actual_mvd, values['MVD'], rel_tol=1e-4, abs_tol=1e-4):
                    raise ValueError(f'{step}: config MVD={values["MVD"]} um but CFD water diameter={actual_mvd} um')
                values['cfd_mvd_verified'] = True
    return values

def case_directory(root, index):
    path = Path(root) / f'state{index - 1}'
    if index < 1 or not path.is_dir():
        raise ValueError(f'Missing CFD state directory: {path}')
    return path

def discover(root, case_count=30, nstart=0, nend=11, feature_root=None):
    root = Path(root).resolve()
    samples, errors = [], []
    for case_index in range(1, case_count + 1):
        case = case_directory(root, case_index)
        reference = None
        for step_index in range(nstart, nend):
            step = case / str(step_index)
            try:
                if not step.is_dir():
                    raise FileNotFoundError(str(step))
                params = conditions(step)
                current = [params[x] for x in CONDITION_FIELDS + ['c', 'p_ref']]
                if reference is None:
                    reference = current
                if any(not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5) for a, b in zip(reference, current)):
                    raise ValueError(f'{step}: freestream conditions change between icing steps')
                source = step / 'potential/0'
                target = latest_time(step / 'twoFluid')
                derived = None
                if feature_root is not None:
                    derived = Path(feature_root).resolve() / case.name / str(step_index)
                    manifest = json.loads((derived / 'feature_manifest.json').read_text(encoding='utf-8'))
                    if manifest['source_signature'] != derived_signature(step):
                        raise ValueError(f'{step}: feature cache is stale or belongs to another mesh')
                sample = {'id': f'{case.name}/{step_index}', 'case': case.name,
                          'step': step_index, 'input_dir': str(source),
                          'target_dir': str(target), 'conditions': params}
                if derived is not None:
                    sample['derived_dir'] = str(derived)
                for name in REQUIRED_INPUTS:
                    field_path(sample_field(sample, name))
                for name in ('U.water', 'p', 'alpha.water'):
                    field_path(target / name)
                samples.append(sample)
            except (OSError, ValueError, KeyError) as exc:
                errors.append({'id': f'{case.name}/{step_index}', 'error': str(exc)})
    return samples, errors

def load_arrays(sample):
    import numpy as np
    source, target = Path(sample['input_dir']), Path(sample['target_dir'])
    params = sample['conditions']
    coordinates = read_field(source / 'C', 3)
    n = len(coordinates)
    if n < 2:
        raise ValueError(f"{sample['id']}: fewer than two cells")
    u = read_field(source / 'U', 3, n)[:, :2]
    p = read_field(source / 'p', 1, n)
    grad_u = read_field(source / 'grad(U)', 9, n)[:, [0, 1, 3, 4]]
    grad_p = read_field(source / 'grad(p)', 3, n)[:, :2]
    distance = read_field(sample_field(sample, 'yWall'), 1, n)
    edge_i = read_field(sample_field(sample, 'edgeI'), integer=True)
    edge_j = read_field(sample_field(sample, 'edgeJ'), integer=True)
    edge_angle = read_field(sample_field(sample, 'edgeAngles')).reshape(-1)
    edge_distance = read_field(sample_field(sample, 'edgeDistances')).reshape(-1)
    if not (len(edge_i) == len(edge_j) == len(edge_angle) == len(edge_distance)) or not len(edge_i):
        raise ValueError(f"{sample['id']}: inconsistent or empty edge lists")
    edge_index = np.stack([edge_i, edge_j])
    if edge_index.min() < 0 or edge_index.max() >= n:
        raise ValueError(f"{sample['id']}: edge index outside [0, {n})")
    if (edge_distance < 0).any() or (distance < 0).any():
        raise ValueError(f"{sample['id']}: negative distance")
    speed, chord, p_ref = params['V_inf'], params['c'], params['p_ref']
    q_ref = 0.5 * speed ** 2
    local = [u / speed, (p - p_ref) / q_ref, grad_u / (speed / chord),
             grad_p / (q_ref / chord), distance / chord, coordinates[:, :2] / chord]
    x = np.concatenate(local, axis=1).astype(np.float32)
    edge = np.stack([edge_angle, edge_distance / chord], axis=1)
    u_water = read_field(target / 'U.water', 3, n)[:, :2]
    p_water = read_field(target / 'p', 1, n)
    alpha = read_field(target / 'alpha.water', 1, n)
    y = np.concatenate([u_water / speed, (p_water - p_ref) / q_ref, alpha], axis=1).astype(np.float32)
    if x.shape != (n, 12) or y.shape != (n, 4):
        raise ValueError(f"{sample['id']}: incorrect feature or output dimensions")
    for label, array in [('x', x), ('edge', edge), ('y', y)]:
        if not np.isfinite(array).all():
            raise ValueError(f"{sample['id']}: nonfinite {label} after scaling")
    return x, edge_index, edge, y

class UCNNGraphDataset:

    def __init__(self, dataPath0, input_features, nstate=30, nstart=0, nend=11, interval=1, feature_root=None):
        import numpy as np
        import torch
        from torch_geometric.data import Data
        if input_features != FEATURES or interval != 1:
            raise ValueError('This dataset expects the fixed 12-feature order and interval=1')
        self.samples, errors = discover(dataPath0, nstate, nstart, nend, feature_root=feature_root)
        if errors:
            Path('data_errors.json').write_text(json.dumps(errors, indent=2), encoding='utf-8')
            raise ValueError(f'{len(errors)} missing/inconsistent samples; see data_errors.json. Nothing was skipped.')
        if len(self.samples) < 2:
            raise ValueError('At least two complete graphs are required')
        chords = {sample['conditions']['c'] for sample in self.samples}
        if len(chords) != 1:
            raise ValueError('This baseline expects one common chord length')
        self.reference_chord = next(iter(chords))
        self._standardized = False
        self.graphs = []
        self._raw_edges = []
        for sample in self.samples:
            x, index, edge, y = load_arrays(sample)
            self._raw_edges.append(edge)
            self.graphs.append(Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(index),
                                    edge_attr=torch.tensor(edge, dtype=torch.float32),
                                    y=torch.from_numpy(y), num_nodes=len(x)))
            print(f"{sample['id']} -> {Path(sample['target_dir']).name}: {len(x)} cells, {edge.shape[0]} edges", flush=True)
        Path('sample_manifest.json').write_text(json.dumps(self.samples, indent=2), encoding='utf-8')
        print(f'Total raw samples loaded: {len(self.graphs)}; node inputs=12, edge inputs=2, outputs=4; statistics not fitted yet')

    def standardize_from_training(self, train_indices, validation_indices):

        import numpy as np
        import torch
        if self._standardized:
            raise RuntimeError('This dataset has already been standardized')
        fit = sorted(int(i) for i in train_indices)
        held_out = sorted(int(i) for i in validation_indices)
        if not fit or not held_out or len(set(fit)) != len(fit) or len(set(held_out)) != len(held_out):
            raise ValueError('Training and validation indices must be nonempty and unique')
        if set(fit) & set(held_out) or set(fit) | set(held_out) != set(range(len(self.graphs))):
            raise ValueError('Training/validation indices must form a disjoint complete split')
        params = {}
        for name, attr in [('x', 'x'), ('edge', 'edge_attr'), ('y', 'y')]:

            arrays = ([self._raw_edges[i] for i in fit] if name == 'edge'
                      else [getattr(self.graphs[i], attr).numpy() for i in fit])
            combined = np.concatenate(arrays, axis=0)
            mean = combined.mean(axis=0)
            std = combined.std(axis=0) + 1e-8
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
                raise ValueError(f'Invalid training-only standardization statistics: {name}')
            params['mean_' + name], params['std_' + name] = mean.tolist(), std.tolist()
            mean_tensor = torch.tensor(mean, dtype=torch.float32)
            std_tensor = torch.tensor(std, dtype=torch.float32)
            for graph in self.graphs:
                transformed = (getattr(graph, attr) - mean_tensor) / std_tensor
                if not torch.isfinite(transformed).all():
                    raise ValueError(f'Nonfinite standardized graph values: {name}')
                setattr(graph, attr, transformed)
            del combined
        params.update(input_features=FEATURES, global_features=GLOBAL_FEATURES,
                      node_feature_dim=12, edge_feature_dim=2, output_dim=4,
                      output_features=['Ud_x', 'Ud_y', 'p', 'alpha_d'],
                      reference_chord=self.reference_chord,
                      standardization_scope='training_graphs_only_after_split',
                      fit_graph_ids=[self.samples[i]['id'] for i in fit],
                      validation_graph_ids=[self.samples[i]['id'] for i in held_out],
                      fit_graph_count=len(fit),
                      fit_node_count=sum(self.graphs[i].num_nodes for i in fit),
                      fit_edge_count=sum(len(self._raw_edges[i]) for i in fit),
                      std_ddof=0, std_epsilon=1e-8,
                      pressure_scaling='legacy_affine_(p-p_ref)/(0.5*V_inf^2)',
                      units={'V_inf': 'm/s', 'alpha_deg': 'deg', 'T_inf': 'K', 'LWC': 'g/m^3', 'MVD': 'micrometre'},
                      angle_definition='atan2(U.org_y,U.org_x), airfoil chord along +x')
        Path('normalization_params.json').write_text(json.dumps(params, indent=2, allow_nan=False), encoding='utf-8')
        self.normalization_params = params
        self._standardized = True
        del self._raw_edges
        print(f'Training-only standardization: {len(fit)} fit graphs; {len(held_out)} validation graphs transformed with fixed training statistics', flush=True)
        return params

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return self.graphs[index]

    def get_sample_graph(self, idx=0):
        def info(graph):
            return {'num_nodes': graph.num_nodes, 'num_edges': graph.edge_index.size(1),
                    'node_feature_dim': graph.x.size(1), 'edge_feature_dim': graph.edge_attr.size(1),
                    'output_dim': graph.y.size(1)}
        return [info(g) for g in self.graphs] if idx is None else info(self.graphs[idx])

def write_conditions(path, samples):
    cases = {}
    for sample in samples:
        cases.setdefault(sample['case'], sample['conditions'])
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['case'] + CONDITION_FIELDS + ['c', 'p_ref'])
        writer.writeheader()
        for case, params in cases.items():
            writer.writerow({'case': case, **{k: params[k] for k in CONDITION_FIELDS + ['c', 'p_ref']}})
