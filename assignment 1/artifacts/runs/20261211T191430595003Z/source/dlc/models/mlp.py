"""A small residual MLP with validation-driven checkpoint restoration."""

import copy
from itertools import product
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..common import seed_everything


class FlowMLP(nn.Module):
    def __init__(self, input_features, width=128, dropout=0.2):
        super().__init__()
        self.input_block = nn.Sequential(nn.Linear(input_features, width),
            nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout))
        self.residual_block = nn.Sequential(nn.Linear(width, width),
            nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout))
        self.output_block = nn.Sequential(nn.Linear(width, width // 2),
            nn.LayerNorm(width // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width // 2, 1))

    def forward(self, features):
        hidden = self.input_block(features)
        hidden = hidden + self.residual_block(hidden)
        return self.output_block(hidden).squeeze(-1)


def candidates(config):
    return [{"lr": lr, "weight_decay": decay}
            for lr, decay in product(config["mlp_learning_rates"], config["mlp_weight_decays"])]


def predict(model, matrix, device="cpu", batch_size=8192):
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            batch = torch.from_numpy(matrix[start:start + batch_size]).to(device)
            scores.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(scores)


def train(parameters, seed, config, train_data, validation_data, output):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train, y_train = train_data
    x_validation, y_validation = validation_data
    model = FlowMLP(x_train.shape[1], config["mlp_width"], config["mlp_dropout"]).to(device)
    dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype("float32")))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=config["mlp_batch_size"], shuffle=True,
                        num_workers=0, generator=generator)
    weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), **parameters)
    best_ap = -np.inf
    best_epoch, stale = 0, 0
    best_state = None
    history = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    for epoch in range(1, config["mlp_max_epochs"] + 1):
        model.train()
        total_loss = 0.0
        for features, targets in loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(targets)
        validation_scores = predict(model, x_validation, device)
        validation_ap = float(average_precision_score(y_validation, validation_scores))
        history.append({"epoch": epoch, "train_weighted_loss": total_loss / len(y_train),
                        "validation_ap": validation_ap})
        if validation_ap > best_ap + 1e-5:
            best_ap, best_epoch, stale = validation_ap, epoch, 0
            best_state = copy.deepcopy({key: tensor.cpu() for key, tensor in model.state_dict().items()})
            torch.save({"state_dict": best_state, "epoch": epoch, "validation_ap": best_ap,
                        "input_features": x_train.shape[1], "parameters": parameters}, output / "best.pt")
        else:
            stale += 1
        print(f"MLP seed={seed} epoch={epoch} loss={history[-1]['train_weighted_loss']:.4f} val_AP={validation_ap:.4f}", flush=True)
        pd.DataFrame(history).to_csv(output / "learning_curve.csv", index=False)
        if stale >= config["mlp_patience"]:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start_time
    model.load_state_dict(best_state)
    model.to("cpu").eval()
    return model, {"train_seconds": train_seconds, "training_device": str(device),
                   "best_epoch": best_epoch, "epochs_run": len(history),
                   "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
                   "best_validation_ap": best_ap, "loss_positive_weight": weight}
