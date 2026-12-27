"""Portable experiment identity. Only Python's standard library runs on the Mac."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from .assets import ROOT, ASSETS, LOCK, ROBOTS, names, verify, sha

SOURCE = ROOT / "source/ddt_lab"
sys.path.insert(0, str(SOURCE))
SETTINGS = ("robot", "terrain", "method", "seed", "envs", "iterations", "save_every")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, data):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(c):
    if set(c) != set(SETTINGS):
        raise ValueError(f"实验字段不符 {set(c) ^ set(SETTINGS)}")
    if c["robot"] not in ROBOTS or c["terrain"] not in ("flat", "rough"):
        raise ValueError("机型为 d1/d1h，地形为 flat/rough")
    if not re.fullmatch("[a-z][a-z0-9_]*", c["method"]) or not (ROOT/"methods"/(c["method"]+".py")).is_file():
        raise ValueError("方法名须与 methods/ 下的文件对应")
    for key, low, high in (("seed", 0, 2**31-1), ("envs", 4, 65536),
                           ("iterations", 1, 10000000), ("save_every", 1, 10000000)):
        if type(c[key]) is not int or not low <= c[key] <= high:
            raise ValueError(f"{key} 需为 {low} 到 {high} 的整数")
    return c


def source_id(method):
    files = [ROOT / "lab.py", ROOT / "methods/__init__.py", ROOT / "methods/baseline.py",
             ROOT / "methods" / (method + ".py")]
    for directory in ("training", "source"):
        files.extend((ROOT/directory).rglob("*.py"))
    return digest({str(p.relative_to(ROOT)): sha(p) for p in files})


def check_import():
    spec = importlib.util.find_spec("ddt_lab")
    if not spec or not spec.origin or Path(spec.origin).resolve() != SOURCE/"ddt_lab/__init__.py":
        raise ValueError("导入了其他仓库的 ddt_lab。请从当前项目根目录运行 lab.py")
    inherited = os.environ.get("DDT_MODEL_DIR")
    if inherited and Path(inherited).resolve() != ASSETS.resolve():
        raise ValueError("DDT_MODEL_DIR 仍指向其他模型。先执行 unset DDT_MODEL_DIR")


def build(c):
    validate(c)
    check_import()
    robot = c["robot"]
    meta = verify()[robot]
    task = "DDT-Velocity-{}-{}-v0".format(c["terrain"].title(), robot.upper())
    registration = SOURCE/"ddt_lab/tasks/manager_based/locomotion/robots"/robot/"__init__.py"
    tree = ast.parse(registration.read_text())
    ids = [kw.value.value for node in ast.walk(tree) if isinstance(node, ast.Call)
           for kw in node.keywords if kw.arg == "id" and isinstance(kw.value, ast.Constant)]
    if ids.count(task) != 1:
        raise ValueError(f"任务未注册或重名 {task}")
    contract = dict(format=1, task=task, robot=robot, terrain=c["terrain"], method=c["method"],
                    seed=c["seed"], envs=c["envs"], source=source_id(c["method"]),
                    lock=digest(LOCK), asset_commit=LOCK["commit"], model=meta,
                    physics_dt=.0025 if robot=="d1h" else .005, decimation=4,
                    obs=[10, 33 if robot=="d1h" else 57], actions=names(robot))
    # Extra iterations and save cadence can change without changing the model.
    return dict(settings=c, contract=contract, identity=digest(contract),
                plan_id=digest([contract, c]))


def local_git():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
            return None
        return dict(head=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        return None


def require_linux():
    if platform.system() != "Linux":
        raise ValueError("Isaac Lab 训练和评估需 Linux + NVIDIA。Mac 可使用 check、plan 和 CPU 测试。")
    if sys.version_info[:2] != (3, 11):
        raise ValueError("请先 conda activate env_isaaclab，使用 Python 3.11")
    check_import()
    missing = [x for x in ("isaaclab", "isaaclab_tasks", "isaacsim", "gymnasium",
                           "torch", "tensorboard") if importlib.util.find_spec(x) is None]
    if missing:
        raise ValueError(f"缺少 {missing}，请检查环境和 IsaacLab editable 路径，勿重装 ddt_lab")
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，请检查驱动、GPU 占用和所选 conda 环境")
    print("CUDA", torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0").item(), torch.__version__)


def previous(checkpoint):
    path = Path(checkpoint).resolve()
    if not path.is_file() or not re.fullmatch(r"model_[1-9][0-9]*\.pt", path.name):
        raise ValueError("请明确指定本模板生成的 model_轮次.pt")
    plan = read(path.parent / "plan.json")
    if build(plan["settings"])["identity"] != plan["identity"]:
        raise ValueError("当前源码、机型、资产或方法与原实验不一致，请回到原版本")
    receipt = read(path.with_suffix(".json"))
    if receipt["identity"] != plan["identity"] or receipt["sha256"] != sha(path):
        raise ValueError("检查点不完整，或与原实验记录不符")
    it = int(path.stem.split("_")[1])
    if receipt["iteration"] != it:
        raise ValueError("检查点轮次与其文件名不一致")
    return path, plan, it
