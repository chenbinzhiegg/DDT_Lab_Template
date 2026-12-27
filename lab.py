#!/usr/bin/env python3
"""D1 / D1H training template. Run without arguments for a read-only plan."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from training.assets import ROOT, ASSETS, LOCK, ROBOTS, verify, install, sha
from training.plan import build, read, dump, previous, require_linux, local_git, SETTINGS


def template_files():
    files = ["lab.py", "README.md", "AGENTS.md", "CLAUDE.md", ".gitignore", ".gitattributes",
             "configs/official.lock.json", "experiments/TEMPLATE.md"]
    for folder, pattern in (("training", "*.py"), ("tests", "*.py"), ("source", "*.py"),
                            ("methods", "*.py"), ("docs", "*.md")):
        files.extend(str(p.relative_to(ROOT)) for p in (ROOT/folder).rglob(pattern)
                     if not any(s.startswith(".") for s in p.relative_to(ROOT).parts))
    return sorted(files)


def pack(dest, settings):
    """Export only the runnable template, including verified inputs, never runs or .git."""
    plan = build(settings)
    files = template_files() + ["STATUS.md", "experiment.json"]
    files.extend("assets/urdfs/"+name for name in LOCK["files"])
    if dest.suffix.lower() != ".zip":
        raise ValueError("目标文件应以 .zip 结尾")
    if any((ROOT/rel).is_symlink() or ROOT not in (ROOT/rel).resolve().parents for rel in files):
        raise ValueError("拒绝打包软链接或外部文件")
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            z.write(ROOT/rel, ROOT.name+"/"+rel)
    print(dest, "· 未包括训练记录和 Git 历史，计划编号", plan["plan_id"])


def fork_project(dest, settings):
    """Start clean. No source .git, user data, run directories or hidden environment files."""
    dest = dest.expanduser().absolute()
    if dest.is_symlink() or dest.exists() or ROOT in dest.resolve().parents:
        raise ValueError("新项目应在模板外的全新目录，不能覆盖或嵌套已有目录")
    dest = dest.resolve()
    if not dest.parent.is_dir():
        raise ValueError("上级目录不存在")
    build(settings)
    files = template_files()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        base = Path(tmp)/"project"
        for rel in sorted(files):
            src = ROOT/rel
            if src.is_symlink() or ROOT not in src.resolve().parents:
                raise ValueError(f"非模板文件 {rel}")
            (base/rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, base/rel)
        dump(base/"experiment.json", settings)
        install(source=ASSETS, dest=base/"assets/urdfs")
        text = ("# 当前实验\n\n新副本，尚未启动仿真或训练。\n\n"
                f"机型 {settings['robot'].upper()} · {settings['terrain']} · {settings['method']}\n\n"
                "下一步先填写 experiments/TEMPLATE.md 的副本，再运行 python3 lab.py check 和 python3 lab.py plan。\n"
                "Linux 短跑、评估和正式训练均待验证。保存计划编号、运行目录、结果和下一步命令。\n")
        (base/"STATUS.md").write_text(text, encoding="utf-8")
        # Keep Git operations local and detached from any parent Git environment.
        git_env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
        def git(*args):
            subprocess.run(["git","-c","core.hooksPath=/dev/null","-c","user.name=DDT Template",
                            "-c","user.email=template@localhost","-c","commit.gpgSign=false",*args],
                           cwd=base, env=git_env, check=True)
        git("init", "-q", "-b", "main")
        git("add", "--", *files, "STATUS.md", "experiment.json")
        git("commit", "-q", "-m", "Start independent DDT training experiment")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        base.rename(dest)
    print("已创建独立仓库", dest, "· 无远程地址，未训练")


def parser():
    p = argparse.ArgumentParser(description="D1 / D1H 仿真训练。默认只看计划，不启动 Isaac。")
    modes = p.add_subparsers(dest="mode")
    a = modes.add_parser("assets", help="从固定官方版本准备资产")
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", type=Path, help="本地官方 urdfs 目录")
    g.add_argument("--download", action="store_true", help="仅下载锁定的 13 个官方文件")
    a = modes.add_parser("check", help="离线预检，--linux 另查运行环境")
    a.add_argument("--linux", action="store_true")
    a.add_argument("--mujoco", action="store_true", help="可选固定基座导入核对")
    a = modes.add_parser("pack", help="生成离线跨机副本，含官方资产，不含训练输出和 Git 历史")
    a.add_argument("dest", type=Path)
    for mode, title in (("new","新建独立仓库"), ("plan","查看可复核计划"), ("smoke","Linux 两轮短跑"),
                        ("train","Linux 训练"), ("resume","从指定检查点续训到总轮次"), ("eval","定速评估")):
        a = modes.add_parser(mode, help=title)
        if mode in ("resume", "eval"):
            a.add_argument("--checkpoint", required=True, type=Path)
            if mode == "resume":
                a.add_argument("--iterations", type=int, required=True, help="目标总轮数")
            else:
                a.add_argument("--eval-seed", type=int, default=10201)
        else:
            a.add_argument("--robot", choices=ROBOTS)
            a.add_argument("--terrain", choices=["flat","rough"])
            a.add_argument("--method")
            a.add_argument("--seed", type=int)
            if mode != "smoke":
                for key in ("envs", "iterations", "save-every"):
                    a.add_argument("--" + key, type=int)
            if mode == "new":
                a.add_argument("dest", type=Path)
        if mode in ("plan", "train", "smoke"):
            a.add_argument("--expect", help="核对 Mac 上的完整计划编号")
        if mode == "plan":
            a.add_argument("--smoke", action="store_true", help="显示两轮短跑计划")
    return p


def show(plan):
    c, s = plan["contract"], plan["settings"]
    print(f"{c['task']} · {c['method']} · seed {c['seed']}")
    print(f"资产 {c['asset_commit'][:10]} · {c['model']['kg']} kg · "
          f"观测 {c['obs']} · {len(c['actions'])} 个动作 · 控制周期 {1000*c['physics_dt']*c['decimation']:g} ms")
    print(f"{s['envs']} 个环境 × {s['iterations']} 轮，每 {s['save_every']} 轮存档，末轮另检查")
    print("计划编号", plan["plan_id"])


def main():
    args = parser().parse_args()
    mode = args.mode or "plan"
    if mode == "assets":
        install(source=args.source, download=args.download)
        print("已验证并安装", len(LOCK["files"]), "个官方文件")
        return
    settings = read(ROOT/"experiment.json")
    if mode == "pack":
        pack(args.dest, settings)
        return
    if mode == "check":
        for robot, info in verify().items():
            print(robot.upper(), info["kg"], "kg,", info["joints"], "个关节，URDF", info["urdf"][:12])
            for terrain in ("flat", "rough"):
                build(dict(settings, robot=robot, terrain=terrain))
        build(settings)
        print("本仓库的 4 个任务入口、源码路径和 13 个官方文件通过离线检查")
        if args.mujoco:
            from training.inspect_urdf import inspect
            inspect()
        if args.linux:
            require_linux()
        return
    ck = None
    if mode in ("eval", "resume"):
        ck, old, it = previous(args.checkpoint)
        settings = old["settings"].copy()
        if mode == "resume":
            if args.iterations <= it:
                raise ValueError(f"--iterations 必须大于已完成轮数 {it}")
            settings["iterations"] = args.iterations
        elif not 0 <= args.eval_seed <= 2**31-1:
            raise ValueError("评估种子超出范围")
    else:
        settings.update({k:vars(args)[k] for k in SETTINGS if vars(args).get(k) is not None})
    if mode == "new":
        fork_project(args.dest, settings)
        return
    if mode == "smoke" or getattr(args, "smoke", False):
        settings.update(envs=32, iterations=2, save_every=1)
    plan = build(settings)
    show(plan)
    if getattr(args, "expect", None) is not None and args.expect != plan["plan_id"]:
        raise ValueError("计划与 Mac 不同，核对代码、机型、资产和参数后再开跑")
    if mode == "plan":
        print("只查看计划，未启动仿真。")
        return
    require_linux()
    if (ROOT/"runs").is_symlink():
        raise ValueError("请使用项目自己的 runs 目录")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + mode + "-" + plan["plan_id"][:8]
    out = ROOT/"runs"/run_id
    out.mkdir(parents=True, exist_ok=False)
    print("运行目录", out, flush=True)
    seed = getattr(args, "eval_seed", None)
    plan.update(mode=mode, git=local_git(), eval_seed=seed, argv=sys.argv[1:],
                parent_sha256=sha(ck) if ck else None)
    dump(out/"plan.json", plan)
    dump(out/"state.json", dict(status="started", pid=os.getpid()))
    try:
        from training.sim import run
        run(plan, out, mode, ck, seed)
    except BaseException as exc:
        dump(out/"state.json", dict(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                    error=type(exc).__name__))
        raise
    dump(out/"state.json", dict(status="completed"))
    print("输出", out)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, ImportError, subprocess.CalledProcessError) as exc:
        sys.exit(f"未完成 · {exc}")
