import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Data, Batch
import numpy as np
import os
import time
import sys
import matplotlib

matplotlib.use('Agg')                    
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import argparse
import random
import json
import copy
from pathlib import Path
import torch_geometric
from case_data import UCNNGraphDataset, FEATURES, write_conditions
from case_split import METHOD, TRAIN_RATIO, split_by_case
from training_cost import CostRecorder

class Logger(object):

    def __init__(self, filename='default.log', add_flag=True, stream=sys.stdout):
        self.terminal = stream
        print("filename:", filename)
        self.filename = filename
        self.add_flag = add_flag

    def write(self, message):
        if self.add_flag:
            with open(self.filename, 'a+') as log:
                self.terminal.write(message)
                log.write(message)
        else:
            with open(self.filename, 'w') as log:
                self.terminal.write(message)
                log.write(message)

    def flush(self):
        pass

class EarlyStopping:

    def __init__(self, save_path, patience=20, verbose=False, delta=0, val_loss=np.inf):
        self.save_path = save_path
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = -val_loss
        self.early_stop = False
        self.val_loss_min = val_loss
        self.delta = delta

        os.makedirs(self.save_path, exist_ok=True)
        print(f"Model save path: {os.path.abspath(self.save_path)}")

    def __call__(self, val_loss, model, graph_info):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, graph_info)
        elif score <= self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, graph_info)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, graph_info):

        print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')

        path = os.path.join(self.save_path, 'model.pth')
        torch.save(model.state_dict(), path)
        print(f"✓ Saved model state dict to {path}")

        try:
            model_cpu = copy.deepcopy(model).cpu()

            class UCNNWrapper(nn.Module):
                def __init__(self, ucnn_model):
                    super().__init__()
                    self.model = ucnn_model

                def forward(self, x, edge_index, edge_attr):
                    data = Data(
                        x=x,
                        edge_index=edge_index,
                        edge_attr=edge_attr,
                        num_nodes=x.size(0)
                    )
                    return self.model(data)

            wrapper = UCNNWrapper(model_cpu)
            wrapper.eval()

            sample_x = torch.rand(100, graph_info['node_feature_dim'])
            sample_edge_index = torch.randint(0, 100, (2, 200))
            sample_edge_attr = torch.rand(200, graph_info['edge_feature_dim'])

            traced_script_module = torch.jit.trace(
                wrapper,
                (sample_x, sample_edge_index, sample_edge_attr)
            )

            pt_path = os.path.join(self.save_path, 'model.pt')
            traced_script_module.save(pt_path)
            print(f"✓ Saved traced model to {pt_path}")

        except Exception as e:
            print(f" Warning: Could not save traced model: {e}")
            print("  Only .pth file saved.")
        self.val_loss_min = val_loss
        Path('checkpoint_info.json').write_text(json.dumps({
            'epoch': current_epoch, 'validation_loss': float(val_loss)
        }, indent=2), encoding='utf-8')

def collate_graphs(batch):

    return Batch.from_data_list(batch)

"""
UCNN 模型
"""

from torch_geometric.nn import MessagePassing

class UnstructuredConvLayer(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='add')

        self.beta = nn.Linear(in_channels, out_channels, bias=False)

        self.self_linear = nn.Linear(in_channels, out_channels, bias=False)

        self.gamma1 = nn.Parameter(torch.randn(1))
        self.gamma2 = nn.Parameter(torch.randn(1))
        self.gamma3 = nn.Parameter(torch.randn(1))
        self.gamma4 = nn.Parameter(torch.randn(1))

        self.bias = nn.Parameter(torch.zeros(out_channels))
                                
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x, edge_index, edge_attr):
        theta, d = edge_attr[:, 0], edge_attr[:, 1]

        w_spatial = (torch.sin(self.gamma1 * theta + self.gamma2) *
                     (self.gamma3 * d + self.gamma4) *
                     torch.exp(-d))        

        neighbor_out = self.propagate(edge_index, x=x, w_spatial=w_spatial)

        self_out = self.self_linear(x)

        out = neighbor_out + self_out + self.bias
                         
        out = torch.relu(self.bn(out))
        return out

    def message(self, x_j, w_spatial):
                         
        msg_lin = self.beta(x_j)                           
        msg = msg_lin * w_spatial.view(-1, 1)
        return msg

from torch.utils.checkpoint import checkpoint

class UCNN(nn.Module):

    def __init__(self, in_channels, out_channels, hidden_dims=[1024, 512, 512, 512, 1024]):
        super().__init__()

        self.enc1 = UnstructuredConvLayer(in_channels, hidden_dims[0])
        self.enc2 = UnstructuredConvLayer(hidden_dims[0], hidden_dims[1])
        self.enc3 = UnstructuredConvLayer(hidden_dims[1], hidden_dims[2])

        self.dec1 = UnstructuredConvLayer(hidden_dims[2], hidden_dims[3])
        self.dec2 = UnstructuredConvLayer(hidden_dims[3] + hidden_dims[1], hidden_dims[4])
        self.dec3 = UnstructuredConvLayer(hidden_dims[4] + hidden_dims[0], out_channels)

        self.output = nn.Linear(out_channels, out_channels)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        if self.training:
                                    
            if not x.requires_grad:
                x.requires_grad_(True)

            x1 = checkpoint(self.enc1, x, edge_index, edge_attr, use_reentrant=False)
            x2 = checkpoint(self.enc2, x1, edge_index, edge_attr, use_reentrant=False)
            x3 = checkpoint(self.enc3, x2, edge_index, edge_attr, use_reentrant=False)

            d1 = checkpoint(self.dec1, x3, edge_index, edge_attr, use_reentrant=False)
            d2 = checkpoint(self.dec2, torch.cat([d1, x2], dim=1), edge_index, edge_attr, use_reentrant=False)
            d3 = checkpoint(self.dec3, torch.cat([d2, x1], dim=1), edge_index, edge_attr, use_reentrant=False)

        else:
            x1 = self.enc1(x, edge_index, edge_attr)
            x2 = self.enc2(x1, edge_index, edge_attr)
            x3 = self.enc3(x2, edge_index, edge_attr)

            d1 = self.dec1(x3, edge_index, edge_attr)
            d2 = self.dec2(torch.cat([d1, x2], dim=1), edge_index, edge_attr)
            d3 = self.dec3(torch.cat([d2, x1], dim=1), edge_index, edge_attr)

        out = self.output(d3)

        return out

"""
训练代码
"""

def get_mean_fenmu(loader, device):

    channels_sum = 0
    total_nodes = 0
    fenmu = 0

    for batch in loader:
        batch = batch.to(device)
        y = batch.y
        channels_sum += torch.sum(y, dim=0)
        total_nodes += y.size(0)

    mean = channels_sum / total_nodes

    for batch in loader:
        batch = batch.to(device)
        y = batch.y
        fenmu += torch.sum(torch.square(y - mean), dim=0)

    return mean, fenmu

def train_epoch(model, loader, optimizer, loss_fn, device):

    model.train()
    total_loss = 0
    total_nodes = 0
    size = len(loader.dataset)

    for batch_idx, batch in enumerate(loader):
        batch = batch.to(device)

        pred = model(batch)

        loss1 = loss_fn(pred[:, 0], batch.y[:, 0])
        loss2 = loss_fn(pred[:, 1], batch.y[:, 1])
        loss3 = loss_fn(pred[:, 2], batch.y[:, 2])
        loss4 = loss_fn(pred[:, 3], batch.y[:, 3])        
        loss = loss1 + loss2 + 10 * loss3 + 12 * loss4        

        optimizer.zero_grad()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss. Stop and inspect the data/log; no samples are skipped.')
        loss.backward()
        optimizer.step()

        try:
            lr = optimizer.param_groups[0]['lr']
        except Exception:
            lr = None

        if batch_idx % 2 == 0:
            current = batch_idx * loader.batch_size
                                      
            batch_avg = loss.item() / batch.num_nodes if batch.num_nodes > 0 else loss.item()
            if lr is not None:
                print(f"loss: {batch_avg:>8f}  lr: {lr:.6e}  [{current:>5d}/{size:>5d}]")
            else:
                print(f"loss: {batch_avg:>8f}  [{current:>5d}/{size:>5d}]")

        total_loss += loss.item()
        total_nodes += batch.num_nodes

    avg_loss = total_loss / total_nodes
    print(f"Training error: Avg loss: {avg_loss:>8f}")
    return avg_loss

def test_epoch(model, loader, loss_fn, device, fenmu):

    model.eval()
                              
    test_loss1 = 0
    test_loss2 = 0
    test_loss3 = 0
    test_loss4 = 0        
    total_nodes = 0
    fenzi = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)

            test_loss1 += loss_fn(pred[:, 0], batch.y[:, 0]).item()
            test_loss2 += loss_fn(pred[:, 1], batch.y[:, 1]).item()
            test_loss3 += loss_fn(pred[:, 2], batch.y[:, 2]).item()
            test_loss4 += loss_fn(pred[:, 3], batch.y[:, 3]).item()        

            total_nodes += batch.num_nodes
            fenzi += torch.sum(torch.square(batch.y - pred), dim=0)

        test_loss1 /= total_nodes
        test_loss2 /= total_nodes
        test_loss3 /= total_nodes
        test_loss4 /= total_nodes        
        test_loss = test_loss1 + test_loss2 + 10 * test_loss3 + 12.0 * test_loss4        

    r2 = 1 - fenzi / fenmu

    print(
        f"Test Error Test loss: {test_loss1:>8f}, {test_loss2:>8f}, {test_loss3:>8f}, {test_loss4:>8f}, Avg loss: {test_loss:>8f}")        
    print(f"          (Ux)          (Uy)          (p)       (alpha)")        
    print(f"Test Score r2: {r2[0]:>8f}, {r2[1]:>8f}, {r2[2]:>8f}, {r2[3]:>8f}")        

    return test_loss, r2

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--run-dir', required=True, help='New result directory outside the CFD data directory')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--feature-root', help='Regenerated features in a separate directory')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--case-count', type=int, default=5)
    parser.add_argument('--step-start', type=int, default=0)
    parser.add_argument('--step-end', type=int, default=10)
    parser.add_argument('--epochs1', type=int, default=1000)
    parser.add_argument('--epochs2', type=int, default=600)
    parser.add_argument('--batch-size1', type=int, default=8)
    parser.add_argument('--batch-size2', type=int, default=4)
    args = parser.parse_args()
    if args.seed is None:
        import secrets
        args.seed = secrets.randbits(32)
    data_root = Path(args.data_root).resolve()
    if args.feature_root:
        args.feature_root = str(Path(args.feature_root).resolve())
    run_dir = Path(args.run_dir).resolve()
    if not data_root.is_dir():
        parser.error(f'Data directory does not exist: {data_root}')
    if run_dir == data_root or data_root in run_dir.parents:
        parser.error('Results must be outside the CFD data directory')
    if run_dir.exists() and any(run_dir.iterdir()):
        parser.error('Run directory is not empty; choose a new --run-dir')
    if min(args.epochs1, args.batch_size1, args.batch_size2) < 1 or args.epochs2 < 0:
        parser.error('Invalid epoch count or batch size')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable in this Python environment; activate the training venv first')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    cost = CostRecorder(run_dir, device)
    Path('run_config.json').write_text(json.dumps({
        **vars(args), 'data_root': str(data_root), 'run_dir': str(run_dir),
        'torch': torch.__version__, 'pyg': torch_geometric.__version__,
        'features': FEATURES, 'loss_weights': [1, 1, 10, 12],
        'split': METHOD, 'train_case_ratio': TRAIN_RATIO,
        'standardization': 'training_graphs_only_after_split',
        'hidden_dims': [1024, 512, 512, 512, 1024],
        'learning_rates': [0.05, 0.01], 'weight_decay': 1e-4,
    }, indent=2), encoding='utf-8')

    batch_size1 = args.batch_size1 
    batch_size2 = args.batch_size2  
    lr1 = 0.05
                 
    lr2 = 0.01
    lrReduceFactor = 0.5
    lrPatience1 = 20
                      
    lrPatience2 = 15
    hidden_layer = [1024, 512, 512, 512, 1024]

    epoch1 = args.epochs1
    epoch2 = args.epochs2

    stopPatience1 = 100
    stopPatience2 = 200

    earlyStopDelt1 = 0.0001
    earlyStopDelt2 = 0.0

    trainingCaseRatio = TRAIN_RATIO
    nOutput = 4
    nstate = args.case_count
    nstart = args.step_start
    nend = args.step_end + 1
    interval = 1
    dataPath0 = str(data_root)

    input_features = FEATURES.copy()
    nInput = len(input_features)
    print(f'Using {device}; 12 inputs and 4 outputs')

    sys.stdout = Logger("log", add_flag=True, stream=sys.stdout)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(args.seed)
        print(f"Random seed: {args.seed}\n")

    start_time = time.time()

    dataset = UCNNGraphDataset(
        dataPath0=dataPath0,
        input_features=input_features,
        nstate=nstate,
        nstart=nstart,
        nend=nend,
        interval=interval,
        feature_root=args.feature_root
    )
    print(f"Total dataset size: {len(dataset)}\n")
    write_conditions('case_parameters.csv', dataset.samples)

    sample_info = dataset.get_sample_graph()

    train_indices, validation_indices, split_record = split_by_case(
        dataset.samples, seed=args.seed, expected_case_count=nstate,
        step_start=nstart, step_end=nend - 1, train_ratio=trainingCaseRatio,
    )
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    test_dataset = torch.utils.data.Subset(dataset, validation_indices)
    Path('split.json').write_text(json.dumps(split_record, indent=2), encoding='utf-8')
    print(f"Case-level split: train={len(split_record['train_cases'])} cases / {len(train_indices)} graphs; "
          f"validation={len(split_record['validation_cases'])} cases / {len(validation_indices)} graphs", flush=True)

    dataset.standardize_from_training(train_dataset.indices, test_dataset.indices)

    train_dataloader1 = DataLoader(train_dataset, batch_size=batch_size1, shuffle=True, collate_fn=collate_graphs)
    test_dataloader1 = DataLoader(test_dataset, batch_size=batch_size1, collate_fn=collate_graphs)
    train_dataloader2 = DataLoader(train_dataset, batch_size=batch_size2, shuffle=True, collate_fn=collate_graphs)
    test_dataloader2 = DataLoader(test_dataset, batch_size=batch_size2, collate_fn=collate_graphs)

    mean, fenmu = get_mean_fenmu(test_dataloader1, device)

    model = UCNN(
        in_channels=sample_info['node_feature_dim'],
        out_channels=sample_info['output_dim'],
        hidden_dims=hidden_layer
    ).to(device)

    cost.attach_model(model)

    loss_fn = nn.MSELoss(reduction='sum')
    optimizer1 = torch.optim.AdamW(model.parameters(), lr=lr1, weight_decay=1e-4)
    scheduler1 = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer1, 'min', factor=lrReduceFactor, patience=lrPatience1)

    writer = SummaryWriter('tensorBoard/loss')
    writer1 = SummaryWriter('tensorBoard/r2')

    x1, x2, y_train, y_test, y_r20, y_r21, y_r22, y_r23 = [], [], [], [], [], [], [], []

    plt.ion()

    save_path = "./"
    early_stopping = EarlyStopping(save_path, patience=stopPatience1, delta=earlyStopDelt1, val_loss=np.inf)
    loss_test_min = np.inf
    epoch_min = 0

    cost.start_stage('stage1', optimizer1, batch_size1, epoch1)
    for t in range(epoch1):
        print(f"Epoch {t + 1}\n-------------------------------")
        current_epoch = t + 1
        model = model.to(device)

        loss_train = train_epoch(model, train_dataloader1, optimizer1, loss_fn, device)
        loss_test, r2 = test_epoch(model, test_dataloader1, loss_fn, device, fenmu)

        if not np.isfinite(loss_test):
            raise RuntimeError('Nonfinite validation loss; inspect data and training log')
        if loss_test < loss_test_min:
            loss_test_min = loss_test
            epoch_min = t + 1

        scheduler1.step(loss_test)

        x1.append(t + 1); x2.append(t + 1)
        y_train.append(loss_train); y_test.append(loss_test)
        y_r20.append(r2.cpu()[0]); y_r21.append(r2.cpu()[1]); y_r22.append(r2.cpu()[2]); y_r23.append(r2.cpu()[3])

        plt.clf()
        plt.subplot(2, 1, 1)
        plt.ylabel('Loss')
        plt.plot(x1, y_train, 'r-.'); plt.plot(x1, y_test, 'c-')
        plt.yscale('symlog')
        plt.legend(["Loss_train", "Loss_test"], loc="upper right")

        plt.subplot(2, 1, 2)
        plt.xlabel('Epoch')
        plt.ylabel('R2')
        plt.plot(x2, y_r20, 'r-.'); plt.plot(x2, y_r21, 'c-'); plt.plot(x2, y_r22, 'y--'); plt.plot(x2, y_r23, 'g:')
        plt.yscale('symlog')
        plt.legend(["R2_Ux", "R2_Uy", "R2_p", "R2_alpha"], loc="lower right")
        plt.pause(0.1)

        writer.add_scalars('Loss', {'train': loss_train, 'test': loss_test}, t + 1)
        writer1.add_scalars('R2', {'r20': r2.cpu()[0], 'r21': r2.cpu()[1], 'r22': r2.cpu()[2], 'r23': r2.cpu()[3]}, t + 1)

        early_stopping(loss_test, model, sample_info)
        cost.epoch_complete(t + 1, loss_train, loss_test, early_stopping.early_stop)
        if early_stopping.early_stop:
            print(f"Early stopping epoch1... epoch_min: {epoch_min}, loss_test_min: {loss_test_min}")
            break

    cost.end_stage()

    print("\n" + "=" * 50)
    print("🚀 触发温和扰动机制，寻找更优全局解...")

    optimizer2 = torch.optim.AdamW(model.parameters(), lr=lr2, weight_decay=1e-4)

    scheduler2 = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer2, 'min', factor=lrReduceFactor, patience=lrPatience2
    )

    early_stopping2 = EarlyStopping(save_path, patience=stopPatience2, delta=earlyStopDelt2, val_loss=loss_test_min)

    cost.start_stage('stage2', optimizer2, batch_size2, epoch2)
    for t2 in range(t + 1, t + 1 + epoch2):
        print(f"Epoch {t2 + 1} (Stage 2)\n-------------------------------")
        current_epoch = t2 + 1
        model = model.to(device)

        loss_train = train_epoch(model, train_dataloader2, optimizer2, loss_fn, device)
        loss_test, r2 = test_epoch(model, test_dataloader2, loss_fn, device, fenmu)

        if not np.isfinite(loss_test):
            raise RuntimeError('Nonfinite validation loss; inspect data and training log')
        if loss_test < loss_test_min:
            loss_test_min = loss_test
            epoch_min = t2 + 1

        scheduler2.step(loss_test)

        x1.append(t2 + 1); x2.append(t2 + 1)
        y_train.append(loss_train); y_test.append(loss_test)
        y_r20.append(r2.cpu()[0]); y_r21.append(r2.cpu()[1]); y_r22.append(r2.cpu()[2]); y_r23.append(r2.cpu()[3])

        plt.clf()
        plt.subplot(2, 1, 1)
        plt.ylabel('Loss')
        plt.plot(x1, y_train, 'r-.'); plt.plot(x1, y_test, 'c-')
        plt.yscale('symlog')
        plt.legend(["Loss_train", "Loss_test"], loc="upper right")

        plt.subplot(2, 1, 2)
        plt.xlabel('Epoch')
        plt.ylabel('R2')
        plt.plot(x2, y_r20, 'r-.'); plt.plot(x2, y_r21, 'c-'); plt.plot(x2, y_r22, 'y--'); plt.plot(x2, y_r23, 'g:')
        plt.yscale('symlog')
        plt.legend(["R2_Ux", "R2_Uy", "R2_p", "R2_alpha"], loc="lower right")
        plt.pause(0.1)

        writer.add_scalars('Loss', {'train': loss_train, 'test': loss_test}, t2 + 1)
        writer1.add_scalars('R2', {'r20': r2.cpu()[0], 'r21': r2.cpu()[1], 'r22': r2.cpu()[2], 'r23': r2.cpu()[3]}, t2 + 1)

        early_stopping2(loss_test, model, sample_info)
        cost.epoch_complete(t2 + 1, loss_train, loss_test, early_stopping2.early_stop)
        if early_stopping2.early_stop:
            print(f"Early stopping epoch2... epoch_min: {epoch_min}, loss_test_min: {loss_test_min}")
            break

    cost.end_stage()

    plt.ioff()
    plt.savefig("lossR2.png")
    writer.close()
    writer1.close()

    print(f"🎉 Done! Best epoch: {epoch_min}, best loss: {loss_test_min}")

    writer.close()
    writer1.close()
                                                                              
    saved = copy.deepcopy(model).cpu()
    saved.load_state_dict(torch.load('model.pth', map_location='cpu', weights_only=True))
    saved.eval()
    if not Path('model.pt').is_file():
        raise RuntimeError('Training saved model.pth, but TorchScript export failed; inspect the log')
    deployed = torch.jit.load('model.pt', map_location='cpu').eval()
    checks = []
    with torch.no_grad():
        for nodes in (7, 19):
            x = torch.zeros(nodes, 12)
            index = torch.stack([torch.arange(nodes), torch.roll(torch.arange(nodes), 1)])
            edge = torch.zeros(nodes, 2)
            reference = saved(Data(x=x, edge_index=index, edge_attr=edge, num_nodes=nodes))
            actual = deployed(x, index, edge)
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
            if list(actual.shape) != [nodes, 4]:
                raise RuntimeError('Exported model has the wrong dynamic shape')
            checks.append({'nodes': nodes, 'shape': list(actual.shape),
                           'max_abs_error': float((actual - reference).abs().max())})
    Path('export_verification.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print('Export verified for two graph sizes: 12 local inputs, 2 edge attributes, 4 outputs.')

    cost.finish()
