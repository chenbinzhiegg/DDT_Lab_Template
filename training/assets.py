"""Verify the exact manufacturer inputs. Never fall back to a neighbouring model."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/urdfs"
LOCK = json.loads((ROOT / "configs/official.lock.json").read_text())
ROBOTS = {"d1": ("FL", "FR", "RL", "RR"), "d1h": ("FL", "FR")}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def urdf(robot):
    return f"{robot}_description/urdf/robot.urdf"


def names(robot):
    return [f"{leg}_{joint}_joint" for leg in ROBOTS[robot]
            for joint in ("hip", "thigh", "calf", "foot")]


def exact(root, rel):
    path = Path(root)
    if Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"无效资产路径 {rel}")
    for part in Path(rel).parts:
        if not path.is_dir() or part not in os.listdir(path):
            raise ValueError(f"缺文件或大小写错误 {rel}。请检查 assets/urdfs 或运行 lab.py assets。")
        path = path / part
        if path.is_symlink():
            raise ValueError(f"资产目录内不使用软链接 {path}")
    return path


def verify(root=ASSETS):
    root = Path(root)
    if root.is_symlink():
        raise ValueError("请使用实体 urdfs 目录")
    for rel, expected in LOCK["files"].items():
        path = exact(root, rel)
        if not path.is_file():
            raise ValueError(f"找不到文件 {path}")
        with path.open("rb") as f:
            if f.read(80).startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"{rel} 只是 Git LFS 指针，请获取真实文件")
        actual = sha(path)
        if actual != expected:
            raise ValueError(f"{rel} 版本不符。需要 {expected[:12]}，实际 {actual[:12]}。"
                             "旧 Mac、EGG 和官方资产不可混用，请勿修改锁文件来绕过检查。")
    info = {}
    for robot in ROBOTS:
        tree = ET.parse(root / urdf(robot))
        joints = [j for j in tree.findall("joint") if j.get("type") != "fixed"]
        if [j.get("name") for j in joints] != names(robot):
            raise ValueError(f"{robot} 关节或顺序不符")
        refs = {m.attrib["filename"].removeprefix("package://") for m in tree.findall(".//mesh")}
        if refs != {rel for rel in LOCK["files"] if rel.endswith(".STL")}:
            raise ValueError(f"{robot} 网格集合不匹配")
        info[robot] = dict(joints=len(joints), mesh_count=len(refs),
                            kg=round(sum(float(m.get("value")) for m in tree.findall(".//mass")), 6),
                            urdf=LOCK["files"][urdf(robot)])
    return info


def install(source=None, download=False, dest=ASSETS):
    """Stage and verify before exposing the directory. No edits to source or existing assets."""
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"已有目录 {dest}，不会覆盖。请先检查并另存旧版本。")
    if (source is None) == (not download):
        raise ValueError("请选择 --source <官方 urdfs 目录> 或 --download")
    if source is not None:
        verify(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "urdfs"
        for rel in LOCK["files"]:
            if Path(rel).is_absolute() or ".." in Path(rel).parts:
                raise ValueError("非法资产路径")
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if download:
                url = f"https://raw.githubusercontent.com/{LOCK['repo']}/{LOCK['commit']}/urdfs/{rel}"
                with urllib.request.urlopen(url, timeout=60) as response, target.open("xb") as out:
                    shutil.copyfileobj(response, out)
            else:
                shutil.copyfile(exact(source, rel), target)
        verify(stage)
        stage.rename(dest)


def for_converter(robot, out):
    """Resolve cross-package meshes in a run-local copy without touching physical fields."""
    import xml.sax.saxutils
    original = ASSETS / urdf(robot)
    if sha(original) != LOCK["files"][urdf(robot)]:
        raise ValueError("URDF 已发生变化")
    data = original.read_bytes()
    for rel in LOCK["files"]:
        if rel.endswith(".STL"):
            target = exact(ASSETS, rel)
            path = xml.sax.saxutils.escape(str(target), {'"': '&quot;'})
            data = data.replace(("package://" + rel).encode(), path.encode())
    if b"package://" in data:
        raise ValueError("模型还有未解析的 package:// 引用")
    dest = out / (robot + ".urdf")
    with dest.open("xb") as f:
        f.write(data)
    return dest
