'''from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field

import torch


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = -1
    best_val: float = float("inf")


def adjust_learning_rate(optimizer, epoch, learning_rate, lradj="type3", logger=None):
    if lradj == 'type3':
        lr = learning_rate if epoch < 3 else learning_rate * (0.9 ** ((epoch - 3) // 1))
    elif lradj == 'type1':
        lr = learning_rate * (0.5 ** ((epoch - 1) // 1))
    elif lradj == 'type2':
        lr_adjust = {2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}
        if epoch in lr_adjust:
            lr = lr_adjust[epoch]
        else:
            return
    else:
        return

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    if logger:
        logger.debug(f"Updating learning rate to {lr}")

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    epochs: int,
    patience: int = 20,
    loss_kwargs: dict | None = None,
    logger: logging.Logger | None = None,
    lradj: str = "type3",
    learning_rate: float = 1e-5,
):
    loss_kwargs = loss_kwargs or {}
    history = TrainHistory()
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    bad_epochs = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []
        n_batches = len(train_loader)
        for i, (x, y) in enumerate(train_loader):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y, **loss_kwargs)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
            # periodic progress log; epochs are slow at high enc_in
            if logger and (i % 10 == 0 or i == n_batches - 1):
                logger.info(f"  epoch {epoch + 1} batch {i + 1}/{n_batches} loss={loss.item():.4f}")

        current_train_loss = sum(train_losses) / max(1, len(train_losses))
        history.train_loss.append(current_train_loss)

        if val_loader is None:
            best_state = copy.deepcopy(model.state_dict())
            if logger:
                logger.info(f"Epoch {epoch + 1:03d} | Train Loss: {current_train_loss:.4f} | No Validation")
            adjust_learning_rate(optimizer, epoch + 1, learning_rate, lradj, logger)
            continue

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                pred = model(x)
                loss = criterion(pred, y, **loss_kwargs)
                val_losses.append(float(loss.detach().cpu()))

        current_val = sum(val_losses) / max(1, len(val_losses))
        history.val_loss.append(current_val)

        if current_val < best_val:
            best_val = current_val
            best_state = copy.deepcopy(model.state_dict())
            history.best_epoch = epoch
            history.best_val = current_val
            bad_epochs = 0
            if logger:
                logger.info(f"Epoch {epoch + 1:03d} | Train Loss: {current_train_loss:.4f} | Val Loss: {current_val:.4f} *BEST*")
        else:
            bad_epochs += 1
            if logger:
                logger.info(f"Epoch {epoch + 1:03d} | Train Loss: {current_train_loss:.4f} | Val Loss: {current_val:.4f} | Patience: {bad_epochs}/{patience}")

        if bad_epochs >= patience:
            if logger:
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
            break

        adjust_learning_rate(optimizer, epoch + 1, learning_rate, lradj, logger)

    model.load_state_dict(best_state)
    return history'''
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field

import torch


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = -1
    best_val: float = float("inf")


def adjust_learning_rate(optimizer, epoch, learning_rate, lradj="type3", logger=None):
    if lradj == 'type3':
        lr = learning_rate if epoch < 3 else learning_rate * (0.9 ** ((epoch - 3) // 1))
    elif lradj == 'type1':
        lr = learning_rate * (0.5 ** ((epoch - 1) // 1))
    elif lradj == 'type2':
        lr_adjust = {2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}
        if epoch in lr_adjust:
            lr = lr_adjust[epoch]
        else:
            return
    else:
        return

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    if logger:
        logger.debug(f"Updating learning rate to {lr}")

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    device,
    epochs: int,
    patience: int = 20,
    loss_kwargs: dict | None = None,
    logger: logging.Logger | None = None,
    lradj: str = "type3",
    learning_rate: float = 1e-5,
):
    loss_kwargs = loss_kwargs or {}
    history = TrainHistory()
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    bad_epochs = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y, **loss_kwargs)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        current_train_loss = sum(train_losses) / max(1, len(train_losses))
        history.train_loss.append(current_train_loss)

        if val_loader is None:
            best_state = copy.deepcopy(model.state_dict())
            if logger:
                logger.info(f"Epoch {epoch + 1:03d} | Train Loss: {current_train_loss:.4f} | No Validation")
            adjust_learning_rate(optimizer, epoch + 1, learning_rate, lradj, logger)
            continue

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                pred = model(x)
                loss = criterion(pred, y, **loss_kwargs)
                val_losses.append(float(loss.detach().cpu()))

        current_val = sum(val_losses) / max(1, len(val_losses))
        history.val_loss.append(current_val)

        if current_val < best_val:
            best_val = current_val
            best_state = copy.deepcopy(model.state_dict())
            history.best_epoch = epoch
            history.best_val = current_val
            bad_epochs = 0
            if logger:
                logger.info(f"Epoch {epoch + 1:03d} | Train Loss: {current_train_loss:.4f} | Val Loss: {current_val:.4f} *BEST*")
        else:
            bad_epochs += 1
            if logger:
                logger.info(f"Epoch {epoch + 1:03d} | Train Loss: {current_train_loss:.4f} | Val Loss: {current_val:.4f} | Patience: {bad_epochs}/{patience}")

        if bad_epochs >= patience:
            if logger:
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
            break

        adjust_learning_rate(optimizer, epoch + 1, learning_rate, lradj, logger)

    model.load_state_dict(best_state)
    return history
