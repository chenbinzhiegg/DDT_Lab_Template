"""Atomic NP3O checkpoints for this template only. No implicit latest-file lookup."""
from pathlib import Path
import math
import torch
from .assets import sha
from .plan import dump


def save(runner, path, identity):
    path = Path(path)
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    alg = runner.alg
    model = alg.actor_critic
    if not all(torch.isfinite(v).all().item() for v in model.state_dict().values()):
        raise FloatingPointError("模型出现非有限值，未保存")
    payload = dict(identity=identity, iteration=runner.current_learning_iteration,
                   model=model.state_dict(), optimizer=alg.optimizer.state_dict(),
                   counts={n: m.count for n, m in model.named_modules()
                           if hasattr(m, "count") and type(m.count) is int},
                   lr=alg.learning_rate, k=alg.k_value)
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    tmp.replace(path)
    dump(path.with_suffix(".json"), dict(identity=identity, iteration=payload["iteration"], sha256=sha(path)))


def restore(runner, path, identity, optimizer):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["identity"] != identity or data["iteration"] != int(Path(path).stem.split("_")[1]):
        raise ValueError("模型身份或训练轮次不符")
    if not math.isfinite(data["lr"]):
        raise ValueError("无效学习率")
    alg = runner.alg
    model = alg.actor_critic
    model.load_state_dict(data["model"], strict=True)
    for name, count in data["counts"].items():
        model.get_submodule(name).count = count
    if optimizer:
        alg.optimizer.load_state_dict(data["optimizer"])
        alg.learning_rate = data["lr"]
        alg.k_value = data["k"].to(alg.device)
    runner.current_learning_iteration = data["iteration"]
