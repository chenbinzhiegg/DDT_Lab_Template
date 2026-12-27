"""One Isaac Lab application per command. Import simulation packages after AppLauncher."""
import csv
import importlib
import importlib.metadata
import math
from pathlib import Path
import platform
import sys

from .assets import ASSETS, for_converter, urdf
from .plan import check_import, dump


def configure(plan, spec, evaluation, seed):
    contract = plan["contract"]
    cfg = spec.kwargs["env_cfg_entry_point"]()
    module, fn = spec.kwargs["np3o_cfg_entry_point"].split(":")
    agent = getattr(importlib.import_module(module), fn)()
    settings = plan["settings"]
    method = importlib.import_module("methods." + settings["method"])
    method.configure(cfg, agent)
    cfg.scene.num_envs = 64 if evaluation else settings["envs"]
    cfg.seed = seed
    cfg.sim.device = "cuda:0"
    cfg.commands.base_velocity.debug_vis = False
    if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.seed = seed
    if evaluation:
        cmd = cfg.commands.base_velocity
        cmd.rel_standing_envs = cmd.rel_heading_envs = 0.
        cmd.heading_command = False
        cmd.ranges.lin_vel_x = (.4, .4)
        cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
        cfg.observations.policy.enable_corruption = False
        for key in ("push_robot", "base_external_force_torque", "add_base_mass",
                    "add_base_inertia", "add_base_com", "randomize_actuator_gains"):
            if hasattr(cfg.events, key):
                setattr(cfg.events, key, None)
        cfg.curriculum.terrain_levels = None
        if cfg.scene.terrain.terrain_generator is not None:
            cfg.scene.terrain.terrain_generator.curriculum = False
    agent["runner"].update(max_iterations=settings["iterations"], save_interval=settings["save_every"])
    if agent["runner"].get("resume"):
        raise ValueError("使用 lab.py resume 和明确检查点")
    if Path(cfg.scene.robot.spawn.asset_path).resolve() != (ASSETS/urdf(settings["robot"])).resolve():
        raise ValueError("环境将加载错误的 URDF")
    if (cfg.sim.dt, cfg.decimation) != (contract["physics_dt"], contract["decimation"]):
        raise ValueError("物理步长或降采样倍数与计划不符")
    if list(cfg.joint_names) != contract["actions"]:
        raise ValueError("策略关节顺序与机型不一致")
    return cfg, agent, method


def score(survived, mae, target=.4):
    return bool(survived and mae <= target * .2)


def evaluate(runner, env, out, dt, seed):
    """First episode only. Once reset, an environment can never re-enter the cohort."""
    import torch
    steps, warmup = round(5 / dt), round(1 / dt)
    n = env.num_envs
    device = env.device
    model = runner.get_inference_policy()
    errors = torch.zeros(n, device=device, dtype=torch.float64)
    end = torch.full((n,), steps + 1, device=device, dtype=torch.long)
    with torch.inference_mode():
        obs = env.reset()
        for step in range(1, steps + 1):
            cmd = env.unwrapped.command_manager.get_command("base_velocity")
            if step == 1 and not torch.allclose(cmd[:, :3], cmd.new_tensor([.4, 0, 0]).expand(n, 3)):
                raise ValueError("实际速度指令偏离评估设定")
            action = model(obs)
            if not torch.isfinite(action).all():
                raise FloatingPointError("策略动作异常")
            obs, _, _, _, done, _ = env.step(action)
            end = torch.where(done.bool().reshape(-1) & (end > step), step, end)
            if step > warmup:
                vel = env.unwrapped.scene["robot"].data.root_lin_vel_b[:, 0]
                if not torch.isfinite(vel).all():
                    raise FloatingPointError("仿真速度异常")
                errors += torch.where(end > step, (vel - .4).abs(), 0.)
    rows = []
    for ix, (stop, err) in enumerate(zip(end.tolist(), errors.tolist())):
        alive = stop > steps
        mae = err / (steps - warmup) if alive else None
        rows.append([ix, int(alive), int(score(alive, mae)), mae, None if alive else stop])
    with (out/"episodes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["env", "no_reset", "success", "mae_mps", "first_reset_step"])
        writer.writerows(rows)
    passed = sum(row[2] for row in rows)
    summary = dict(seed=seed, trials=n, successes=passed, no_reset=sum(row[1] for row in rows),
                   rate=passed/n, target_mps=.4, tolerance_mps=.08, dt=dt, steps=steps, warmup=warmup)
    dump(out/"metrics.json", summary)
    print(f"5 秒无重置且后 4 秒速度达标 {passed}/{n}，结果见 {out}/episodes.csv")


def run(plan, out, mode, checkpoint, eval_seed):
    from isaaclab.app import AppLauncher
    sys.argv = [sys.argv[0]]
    launcher = AppLauncher(headless=True, device="cuda:0")
    app = launcher.app
    env = runner = None
    try:
        check_import()
        import gymnasium as gym
        import torch
        from isaaclab.utils.io import dump_yaml
        import ddt_lab.tasks  # register after launching the simulator
        from ddt_lab.algorithms.np3o import IsaacLabNP3OWrapper, OnConstraintPolicyRunner
        check_import()
        versions = {}
        for module in ("isaaclab", "isaaclab_tasks", "isaacsim", "torch", "gymnasium", "numpy"):
            try:
                versions[module] = importlib.metadata.version(module)
            except importlib.metadata.PackageNotFoundError:
                versions[module] = "unknown"
        dump(out/"environment.json", dict(python=platform.python_version(), packages=versions,
             gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, torch=str(torch.__version__)))
        evaluation = mode == "eval"
        c = plan["contract"]
        seed = eval_seed if evaluation else c["seed"]
        torch.manual_seed(seed)
        cfg, agent, method = configure(plan, gym.spec(c["task"]), evaluation, seed)
        cfg.log_dir = str(out)
        # Distinct conversion output per run, including when both URDFs are named robot.urdf.
        cfg.scene.robot.spawn.asset_path = str(for_converter(c["robot"], out))
        cfg.scene.robot.spawn.usd_dir = str(out/"usd")
        cfg.scene.robot.spawn.usd_file_name = c["robot"] + ".usd"
        cfg.scene.robot.spawn.force_usd_conversion = True
        env = gym.make(c["task"], cfg=cfg, render_mode=None)
        wrapped = IsaacLabNP3OWrapper(env, device="cuda:0")
        if list(wrapped.policy_obs_shape) != c["obs"] or wrapped.num_actions != len(c["actions"]):
            raise ValueError(f"模型输入输出维度不匹配 {wrapped.policy_obs_shape}, {wrapped.num_actions}")
        if set(env.unwrapped.scene["robot"].joint_names) != set(c["actions"]):
            raise ValueError("PhysX 实际关节集合不匹配")
        expected = [f"{leg.lower()}_{term}" for leg in ("FL", "FR", "RL", "RR")[:wrapped.num_actions//4]
                    for term in ("leg_pos", "foot_vel")]
        if list(env.unwrapped.action_manager.active_terms) != expected:
            raise ValueError("环境动作执行顺序错误")
        if not math.isclose(env.unwrapped.step_dt, c["physics_dt"]*c["decimation"]):
            raise ValueError("实际控制周期错误")
        dump_yaml(str(out/"env.yaml"), cfg)
        dump_yaml(str(out/"agent.yaml"), agent)
        cls = method.runner_type(OnConstraintPolicyRunner)
        runner = cls(wrapped, agent, log_dir=None if evaluation else str(out), device="cuda:0")
        runner.identity = plan["identity"]
        if checkpoint:
            runner.load(checkpoint, load_optimizer=not evaluation)
        if evaluation:
            evaluate(runner, wrapped, out, env.unwrapped.step_dt, seed)
        else:
            remaining = plan["settings"]["iterations"] - runner.current_learning_iteration
            if remaining < 1:
                raise ValueError("已达到目标轮次")
            runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
            final = out / f"model_{plan['settings']['iterations']}.pt"
            if not final.is_file() or not final.with_suffix(".json").is_file():
                raise RuntimeError("训练未产生完整末档")
            if mode == "smoke":
                runner.load(final, load_optimizer=False)
                with torch.inference_mode():
                    action = runner.get_inference_policy()(wrapped.get_observations())
                    if not torch.isfinite(action).all():
                        raise FloatingPointError("短跑回读失败")
                    wrapped.step(action)
    finally:
        try:
            if runner is not None and runner.writer is not None:
                runner.writer.close()
            if env is not None:
                env.close()
        finally:
            app.close()
