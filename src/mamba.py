"""Mamba (selective state space model) для прогноза инфляции на 1 шаг вперёд.

Компактная реализация на чистом PyTorch, без CUDA-расширения ``mamba_ssm``:
блок Mamba с селективным сканом по времени, depthwise-свёрткой и гейтированием.
Входное окно всех переменных [batch, lookback, n_vars] проецируется в d_model,
проходит через N блоков Mamba, последний скрытый вектор предсказывает значения
всех переменных в следующем месяце; оценивается канал ``inflation``.

Протокол обучения и оценивания общий с ITransformer (``src.neural``): те же
сплиты, переобучение на каждом origin'е только на прошлой истории,
стандартизация по обучающей истории, MSE по инфляции.
"""

import math
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from . import config
from .neural import run_neural_model

warnings.filterwarnings("ignore")


class MambaBlock(nn.Module):
    """Один блок селективной модели пространства состояний (S6)."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = max(1, math.ceil(d_model / 16))
        self.dropout = dropout

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # A = -(1, 2, ..., d_state) в логарифмическом представлении; D — skip
        a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # инициализация dt как в оригинальной Mamba
        dt_init_std = self.dt_rank ** -0.5 * 0.1
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt_min, dt_max = 0.001, 0.1
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_min)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, d_model]
        batch, seq_len, _ = x.shape
        x, res = self.in_proj(x).split([self.d_inner, self.d_inner], dim=-1)
        x = self.conv1d(x.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        x = F.silu(x)

        dt, b_ssm, c_ssm = torch.split(
            self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))         # [batch, seq_len, d_inner]
        a = -torch.exp(self.A_log)                # [d_inner, d_state]

        # селективный скан: h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t
        h = torch.zeros(batch, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            dt_t = dt[:, t, :].unsqueeze(-1)      # [batch, d_inner, 1]
            d_a = torch.exp(dt_t * a.unsqueeze(0))
            d_b = dt_t * b_ssm[:, t, :].unsqueeze(1)
            h = d_a * h + d_b * x[:, t, :].unsqueeze(-1)
            ys.append((h * c_ssm[:, t, :].unsqueeze(1)).sum(dim=-1))
        y = torch.stack(ys, dim=1)                # [batch, seq_len, d_inner]
        y = y + x * self.D
        y = y * F.silu(res)
        y = F.dropout(y, p=self.dropout, training=self.training)
        return self.out_proj(y)


class TimeSeriesMamba(nn.Module):
    """Входное окно -> блоки Mamba по времени -> прогноз всех переменных."""

    def __init__(self, n_vars: int, d_model: int, d_state: int, d_conv: int,
                 expand: int, n_layers: int, dropout: float, pred_len: int = 1):
        super().__init__()
        self.n_vars = n_vars
        self.pred_len = pred_len
        self.input_proj = nn.Linear(n_vars, d_model)
        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand, dropout)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.out_proj = nn.Linear(d_model, n_vars * pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, n_vars]
        batch = x.shape[0]
        h = self.input_proj(x)
        for block, norm in zip(self.blocks, self.norms):
            h = h + block(norm(h))
        last = h[:, -1, :]                        # последний месяц окна
        return self.out_proj(last).view(batch, self.pred_len, self.n_vars)


def _mamba_config() -> dict:
    return {
        "lookback": config.MAMBA_LOOKBACK,
        "d_model": config.MAMBA_D_MODEL,
        "d_state": config.MAMBA_D_STATE,
        "d_conv": config.MAMBA_D_CONV,
        "expand": config.MAMBA_EXPAND,
        "n_layers": config.MAMBA_N_LAYERS,
        "dropout": config.MAMBA_DROPOUT,
        "lr": config.MAMBA_LR,
        "weight_decay": config.MAMBA_WEIGHT_DECAY,
        "epochs": config.MAMBA_EPOCHS,
        "batch_size": config.MAMBA_BATCH_SIZE,
        "seed": config.MAMBA_SEED,
        "variables": config.NEURAL_VARIABLES,
        "target": config.NEURAL_TARGET,
        "early_stopping": config.MAMBA_EARLY_STOPPING,
        "val_size": config.EARLY_STOPPING_VAL_SIZE,
        "patience": config.EARLY_STOPPING_PATIENCE,
    }


def run_mamba(df=None, save: bool = True, splits=None):
    """Прогнать Mamba на основной схеме сплитов."""
    cfg = _mamba_config()

    def factory():
        return TimeSeriesMamba(
            len(cfg["variables"]), cfg["d_model"], cfg["d_state"],
            cfg["d_conv"], cfg["expand"], cfg["n_layers"], cfg["dropout"])

    return run_neural_model("Mamba", cfg, factory,
                            config.MAMBA_RESULTS_CSV, config.MAMBA_PREDICTIONS_CSV,
                            "pred_mamba", df=df, splits=splits, save=save)
