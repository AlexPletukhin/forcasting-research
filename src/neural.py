"""Нейросетевые модели: общий протокол обучения и ITransformer.

ITransformer (Liu et al., ICLR 2024): временной ряд каждой переменной (variate)
проецируется в один токен, Transformer-энкодер применяет self-attention между
переменными, а не между шагами времени; проекция токена даёт прогноз на
``horizon`` шагов для всех переменных, оценивается канал ``inflation``.

Общий протокол для нейросетевых моделей:
- те же сплиты ``rolling_origin_splits`` (расширяющееся окно, тест 2015-01 …
  2021-12);
- на каждой тестовой точке модель обучается заново, только на истории до неё;
- стандартизация переменных оценивается по обучающей истории (без утечек);
- функция потерь — MSE по каналу инфляции;
- при нехватке истории (меньше одного обучающего примера) — fallback на
  предыдущее значение, как у SARIMAX/ARIMA.
"""

import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config
from .dataset import load_dataset
from .models import evaluate
from .splits import rolling_origin_splits

warnings.filterwarnings("ignore")


class ITransformer(nn.Module):
    """Инвертированный Transformer: токены — переменные, а не шаги времени."""

    def __init__(self, seq_len: int, d_model: int, n_heads: int, n_layers: int,
                 d_ff: int, dropout: float, pred_len: int = 1):
        super().__init__()
        self.embed = nn.Linear(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.project = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, n_vars]
        tokens = self.embed(x.transpose(1, 2))   # [batch, n_vars, d_model]
        hidden = self.encoder(tokens)            # attention между переменными
        out = self.project(hidden)               # [batch, n_vars, pred_len]
        return out.transpose(1, 2)               # [batch, pred_len, n_vars]


def _model_config() -> dict:
    return {
        "seq_len": config.NEURAL_LOOKBACK,
        "d_model": config.NEURAL_D_MODEL,
        "n_heads": config.NEURAL_N_HEADS,
        "n_layers": config.NEURAL_N_LAYERS,
        "d_ff": config.NEURAL_D_FF,
        "dropout": config.NEURAL_DROPOUT,
        "lr": config.NEURAL_LR,
        "weight_decay": config.NEURAL_WEIGHT_DECAY,
        "epochs": config.NEURAL_EPOCHS,
        "batch_size": config.NEURAL_BATCH_SIZE,
        "seed": config.NEURAL_SEED,
        "lookback": config.NEURAL_LOOKBACK,
        "variables": config.NEURAL_VARIABLES,
        "target": config.NEURAL_TARGET,
        "early_stopping": config.NEURAL_EARLY_STOPPING,
        "val_size": config.EARLY_STOPPING_VAL_SIZE,
        "patience": config.EARLY_STOPPING_PATIENCE,
    }


def _windows(values: np.ndarray, lookback: int, train_end: int):
    """Обучающие примеры: окно [u-lookback, u) -> все переменные в месяце u."""
    xs, ys = [], []
    for u in range(lookback, train_end):
        xs.append(values[u - lookback:u])
        ys.append(values[u])
    if not xs:
        return None, None
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def train_and_forecast(values: np.ndarray, test_idx: int, cfg: dict,
                       model_factory) -> tuple[float, bool]:
    """Обучить модель на истории до test_idx и спрогнозировать целевую переменную.

    ``cfg`` должен содержать ключи: lookback, variables, target, epochs,
    batch_size, lr, weight_decay, seed. ``model_factory()`` создаёт модель.
    Возвращает (прогноз в исходных единицах, был ли использован fallback).
    """
    lookback = cfg["lookback"]
    target_idx = cfg["variables"].index(cfg["target"])
    if test_idx < lookback:
        return float(values[test_idx - 1, target_idx]), True

    history = values[:test_idx]                 # всё, что известно до теста
    X, Y = _windows(history, lookback, test_idx)
    if X is None:
        return float(values[test_idx - 1, target_idx]), True

    # стандартизация по обучающей истории (без тестового месяца)
    mean = history.mean(axis=0)
    std = history.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = ((X - mean) / std).astype(np.float32)
    Ys = ((Y - mean) / std).astype(np.float32)
    x_test = ((values[test_idx - lookback:test_idx] - mean) / std).astype(np.float32)

    torch.manual_seed(cfg["seed"])
    model = model_factory()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    loss_fn = nn.MSELoss()
    X_t = torch.from_numpy(Xs)
    Y_t = torch.from_numpy(Ys).unsqueeze(1)     # [n, 1, n_vars]

    # опциональный early stopping по последним val_size origin'ам обучающей истории
    early = bool(cfg.get("early_stopping", False))
    val_size = int(cfg.get("val_size", 0))
    patience = int(cfg.get("patience", 0))

    if early and val_size > 0 and len(X_t) > val_size + 2:
        X_tr, Y_tr = X_t[:-val_size], Y_t[:-val_size]
        X_va, Y_va = X_t[-val_size:], Y_t[-val_size:]
        best_state = None
        best_loss = float("inf")
        wait = 0
        for _ in range(cfg["epochs"]):
            model.train()
            perm = torch.randperm(len(X_tr))
            for start in range(0, len(X_tr), cfg["batch_size"]):
                idx = perm[start:start + cfg["batch_size"]]
                opt.zero_grad()
                pred = model(X_tr[idx])
                loss = loss_fn(pred[:, :, target_idx], Y_tr[idx][:, :, target_idx])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_pred = model(X_va)
                val_loss = float(loss_fn(val_pred[:, :, target_idx], Y_va[:, :, target_idx]))
            if val_loss < best_loss - 1e-8:
                best_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if patience > 0 and wait >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
    else:
        model.train()
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(len(X_t))
            for start in range(0, len(X_t), cfg["batch_size"]):
                idx = perm[start:start + cfg["batch_size"]]
                opt.zero_grad()
                pred = model(X_t[idx])
                loss = loss_fn(pred[:, :, target_idx], Y_t[idx][:, :, target_idx])
                loss.backward()
                opt.step()

    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(x_test).unsqueeze(0))
        value = float(pred_scaled[0, 0, target_idx])
    return value * float(std[target_idx]) + float(mean[target_idx]), False


def run_neural_model(name: str, cfg: dict, model_factory,
                     results_csv, predictions_csv, pred_col: str,
                     df: pd.DataFrame | None = None,
                     splits: list[dict] | None = None,
                     save: bool = True):
    """Прогнать нейросетевую модель на основной схеме сплитов."""
    config.ensure_dirs()
    if df is None:
        df = load_dataset()
    if splits is None:
        splits = rolling_origin_splits(df)

    values = df[cfg["variables"]].to_numpy(dtype=float)
    y_true, y_pred, y_prev = [], [], []
    fallback = 0
    for i, s in enumerate(splits):
        t = s["test_idx"]
        pred, used_fallback = train_and_forecast(values, t, cfg, model_factory)
        fallback += int(used_fallback)
        y_true.append(df["inflation"].iloc[t])
        y_pred.append(pred)
        y_prev.append(df["inflation"].iloc[t - 1])
        if (i + 1) % 10 == 0 or (i + 1) == len(splits):
            print(f"  {name}: {i + 1}/{len(splits)}")

    res_df = pd.DataFrame([evaluate(name, y_true, y_pred, y_prev)])
    print(f"\n=== РЕЗУЛЬТАТЫ {name} ===")
    print(res_df.to_string(index=False))
    print(f"Fallback (не хватило истории): {fallback}")

    preds_df = pd.DataFrame({
        "test_date": [s["test_date"] for s in splits],
        "y_true": y_true,
        "y_prev": y_prev,
        pred_col: y_pred,
    })

    if save:
        res_df.to_csv(results_csv, index=False)
        preds_df.to_csv(predictions_csv, index=False)
        print(f"Сохранено в {results_csv.relative_to(config.ROOT)} "
              f"и {predictions_csv.relative_to(config.ROOT)}")

    return res_df, preds_df


def run_itransformer(df: pd.DataFrame | None = None, save: bool = True,
                     splits: list[dict] | None = None):
    """Прогнать ITransformer на основной схеме сплитов."""
    cfg = _model_config()

    def factory():
        return ITransformer(cfg["seq_len"], cfg["d_model"], cfg["n_heads"],
                            cfg["n_layers"], cfg["d_ff"], cfg["dropout"])

    return run_neural_model("ITransformer", cfg, factory,
                            config.ITRANSFORMER_RESULTS_CSV,
                            config.ITRANSFORMER_PREDICTIONS_CSV,
                            "pred_itransformer", df=df, splits=splits, save=save)
