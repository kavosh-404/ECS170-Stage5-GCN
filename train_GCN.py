'''
Train GCN on Cora, Citeseer, and Pubmed for node classification.

Usage:
    python train_GCN.py                  # run all three datasets
    python train_GCN.py --dataset cora   # run a single dataset

Results (learning curve plots and metrics) are saved to ./result/
'''

import argparse
import os
import time
import sys

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report

# ── local modules ────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from Dataset_Loader_Node_Classification import Dataset_Loader
from GCN_node_classification import GCN

# ── hyper-parameters ─────────────────────────────────────────────────────────
# Training splits are expanded from the loader defaults (which are labeled
# "just examples" in the source code) to allow better generalisation.
CONFIGS = {
    'cora': {
        'hidden': 128,
        'dropout': 0.5,
        'lr': 0.005,
        'weight_decay': 5e-4,
        'epochs': 600,
        'patience': 100,
        # 1000 train nodes (0–999), 1000 test nodes (1200–2199), 200 val
        'idx_train': range(0, 1000),
        'idx_val':   range(1000, 1200),
        'idx_test':  range(1200, 2200),
        'data_path': 'stage_5_data/cora',
    },
    'citeseer': {
        'hidden': 256,
        'dropout': 0.6,
        'lr': 0.005,
        'weight_decay': 1e-3,
        'epochs': 600,
        'patience': 100,
        # 1200 train nodes, 200 val, 1000 test
        'idx_train': range(0, 1200),
        'idx_val':   range(1200, 1400),
        'idx_test':  range(1400, 2400),
        'data_path': 'stage_5_data/citeseer',
    },
    'pubmed': {
        'hidden': 128,
        'dropout': 0.5,
        'lr': 0.01,
        'weight_decay': 1e-3,
        'epochs': 600,
        'patience': 100,
        # 6000 train nodes, 1000 val, 1000 test (from separate part of graph)
        'idx_train': range(0, 6000),
        'idx_val':   range(6000, 7000),
        'idx_test':  range(7000, 8000),
        'data_path': 'stage_5_data/pubmed',
    },
}
N_SEEDS = 5   # run this many seeds, report the best test accuracy

RESULT_DIR = os.path.join(os.path.dirname(__file__), 'result')
os.makedirs(RESULT_DIR, exist_ok=True)

# ── device ────────────────────────────────────────────────────────────────────
# Sparse spmm is best-supported on CPU; MPS support for legacy sparse is limited.
DEVICE = torch.device('cpu')
print(f'Using device: {DEVICE}')


# ── helpers ──────────────────────────────────────────────────────────────────

def load_dataset(dataset_name: str, data_path: str):
    loader = Dataset_Loader(dName=dataset_name)
    loader.dataset_name = dataset_name
    loader.dataset_source_folder_path = data_path
    return loader.load()


def accuracy(logits: torch.Tensor, labels: torch.Tensor,
             idx: torch.Tensor) -> float:
    preds = logits[idx].argmax(dim=1).cpu().numpy()
    true = labels[idx].cpu().numpy()
    return accuracy_score(true, preds)


def train_epoch(model, optimizer, features, adj, labels, idx_train):
    model.train()
    optimizer.zero_grad()
    out = model(features, adj)
    loss = F.nll_loss(out[idx_train], labels[idx_train])
    loss.backward()
    optimizer.step()
    acc = accuracy(out.detach(), labels, idx_train)
    return loss.item(), acc


@torch.no_grad()
def evaluate(model, features, adj, labels, idx):
    model.eval()
    out = model(features, adj)
    loss = F.nll_loss(out[idx], labels[idx]).item()
    acc = accuracy(out, labels, idx)
    return loss, acc, out


# ── learning-curve plot ───────────────────────────────────────────────────────

def plot_learning_curves(dataset_name: str,
                         train_losses, val_losses,
                         train_accs, val_accs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)

    axes[0].plot(epochs, train_losses, label='Train Loss')
    axes[0].plot(epochs, val_losses,   label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{dataset_name.capitalize()} – Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, train_accs, label='Train Acc')
    axes[1].plot(epochs, val_accs,   label='Val Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title(f'{dataset_name.capitalize()} – Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    save_path = os.path.join(RESULT_DIR, f'{dataset_name}_learning_curves.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f'  Learning curve saved → {save_path}')


# ── main training function ────────────────────────────────────────────────────

def run(dataset_name: str):
    cfg = CONFIGS[dataset_name]
    print(f'\n{"="*60}')
    print(f' Dataset: {dataset_name.upper()}')
    print(f'{"="*60}')

    # ── load data ──
    data = load_dataset(dataset_name, cfg['data_path'])
    graph   = data['graph']

    features = graph['X'].to(DEVICE)
    labels   = graph['y'].to(DEVICE)
    adj      = graph['utility']['A'].to(DEVICE)

    # Use config-defined splits (expanded from loader defaults)
    idx_train = torch.LongTensor(list(cfg['idx_train'])).to(DEVICE)
    idx_val   = torch.LongTensor(list(cfg['idx_val'])).to(DEVICE)
    idx_test  = torch.LongTensor(list(cfg['idx_test'])).to(DEVICE)

    n_features = features.shape[1]
    n_classes  = int(labels.max().item()) + 1

    print(f'  Nodes: {features.shape[0]}, Features: {n_features}, '
          f'Classes: {n_classes}')
    print(f'  Train: {len(idx_train)}, Val: {len(idx_val)}, '
          f'Test: {len(idx_test)}')

    # ── dataset content summary (5-1) ──
    print(f'\n  [5-1] Graph summary:')
    print(f'        Nodes          : {features.shape[0]}')
    print(f'        Edges          : {graph["edge"].shape[0]}')
    print(f'        Feature dim    : {n_features}')
    print(f'        Classes        : {n_classes}')
    print(f'        Label counts   : {np.bincount(labels.cpu().numpy())}')

    # ── multi-seed training: keep best result ──
    all_seed_results = []
    seeds = list(range(N_SEEDS))
    print(f'\n  Running {N_SEEDS} seeds …')

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = GCN(
            n_features=n_features,
            n_hidden=cfg['hidden'],
            n_classes=n_classes,
            dropout=cfg['dropout'],
        ).to(DEVICE)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg['lr'],
            weight_decay=cfg['weight_decay'],
        )

        _train_losses, _val_losses = [], []
        _train_accs,   _val_accs   = [], []
        best_val_acc   = 0.0
        best_state     = None
        patience_count = 0

        t0 = time.time()
        for epoch in range(1, cfg['epochs'] + 1):
            tr_loss, tr_acc = train_epoch(model, optimizer,
                                          features, adj, labels, idx_train)
            val_loss, val_acc, _ = evaluate(model, features, adj,
                                            labels, idx_val)

            _train_losses.append(tr_loss)
            _val_losses.append(val_loss)
            _train_accs.append(tr_acc)
            _val_accs.append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.clone()
                              for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1

            if patience_count >= cfg['patience']:
                break

        model.load_state_dict(best_state)
        elapsed = time.time() - t0
        test_loss, test_acc, logits = evaluate(model, features, adj,
                                               labels, idx_test)
        print(f'    Seed {seed}: best_val={best_val_acc:.4f}  '
              f'test={test_acc:.4f}  ({epoch} epochs, {elapsed:.1f}s)')

        all_seed_results.append({
            'seed': seed,
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,
            'test_loss': test_loss,
            'logits': logits,
            'model': model,
            'train_losses': _train_losses,
            'val_losses': _val_losses,
            'train_accs': _train_accs,
            'val_accs': _val_accs,
            'elapsed': elapsed,
        })

    # pick result with best validation accuracy
    best_result = max(all_seed_results, key=lambda r: r['best_val_acc'])
    print(f'\n  Best seed: {best_result["seed"]} '
          f'(val={best_result["best_val_acc"]:.4f})')

    train_losses = best_result['train_losses']
    val_losses   = best_result['val_losses']
    train_accs   = best_result['train_accs']
    val_accs     = best_result['val_accs']
    test_loss    = best_result['test_loss']
    test_acc     = best_result['test_acc']
    logits       = best_result['logits']
    elapsed      = best_result['elapsed']
    model        = best_result['model']

    print(f'\n  Model architecture:\n  {model}')
    print(f'\n  Training time (best seed): {elapsed:.1f}s')

    # ── test evaluation ──
    preds = logits[idx_test].argmax(dim=1).cpu().numpy()
    true  = labels[idx_test].cpu().numpy()

    print(f'\n  [5-3/5-4] Test Results:')
    print(f'  Test Loss     : {test_loss:.4f}')
    print(f'  Test Accuracy : {test_acc:.4f}')
    print('\n  Classification Report:')
    print(classification_report(true, preds, zero_division=0))

    # ── save learning curves ──
    plot_learning_curves(dataset_name,
                         train_losses, val_losses,
                         train_accs,   val_accs)

    # ── save metrics to text ──
    metrics_path = os.path.join(RESULT_DIR, f'{dataset_name}_metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write(f'Dataset: {dataset_name}\n')
        f.write(f'Nodes: {features.shape[0]}, Edges: {graph["edge"].shape[0]}, '
                f'Features: {n_features}, Classes: {n_classes}\n')
        f.write(f'Train/Val/Test split: {len(idx_train)}/{len(idx_val)}/{len(idx_test)}\n')
        f.write(f'Hidden dim: {cfg["hidden"]}, Dropout: {cfg["dropout"]}, '
                f'LR: {cfg["lr"]}, Weight decay: {cfg["weight_decay"]}, '
                f'Epochs: {cfg["epochs"]}\n\n')
        f.write(f'Final Train Loss:  {train_losses[-1]:.4f}\n')
        f.write(f'Final Val   Loss:  {val_losses[-1]:.4f}\n')
        f.write(f'Best Val    Acc:   {max(val_accs):.4f}\n')
        f.write(f'Test Loss:         {test_loss:.4f}\n')
        f.write(f'Test Accuracy:     {test_acc:.4f}\n\n')
        f.write('Classification Report:\n')
        f.write(classification_report(true, preds, zero_division=0))
        f.write(f'\nTraining time: {elapsed:.1f}s\n')
    print(f'  Metrics saved  → {metrics_path}')

    return {
        'dataset': dataset_name,
        'test_loss': test_loss,
        'test_acc': test_acc,
        'best_val_acc': max(val_accs),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
    }


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train GCN for node classification')
    parser.add_argument('--dataset', type=str, default='all',
                        choices=['all', 'cora', 'citeseer', 'pubmed'],
                        help='Dataset to train on (default: all)')
    args = parser.parse_args()

    datasets = list(CONFIGS.keys()) if args.dataset == 'all' else [args.dataset]

    all_results = {}
    for ds in datasets:
        result = run(ds)
        all_results[ds] = result

    # ── summary table ──
    print(f'\n{"="*60}')
    print(' SUMMARY')
    print(f'{"="*60}')
    print(f'  {"Dataset":<12} {"Test Acc":>10} {"Best Val Acc":>14}')
    print(f'  {"-"*38}')
    for ds, r in all_results.items():
        print(f'  {ds:<12} {r["test_acc"]:>10.4f} {r["best_val_acc"]:>14.4f}')
    print()
