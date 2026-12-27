"""Synthetic tensors exercise actual NP3O updates without claiming physics validation."""
import importlib.util
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from training.plan import SOURCE, ROOT, build, dump, previous, read
from training.sim import evaluate

HAS_TORCH = all(importlib.util.find_spec(k) for k in ("torch","tensorboard"))
if HAS_TORCH:
    import torch
    from ddt_lab.algorithms.np3o import OnConstraintPolicyRunner


class Inputs:
    def __init__(self, d1):
        frame, actions, priv = (57,16,36) if d1 else (33,8,18)
        self.num_envs, self.num_actions, self.num_costs = 8, actions, 2
        self.max_episode_length = 250
        self.episode_length_buf = torch.zeros(8,dtype=torch.long)
        critic = frame + 3 + priv
        self.cfg = NS(env=NS(n_proprio=frame, n_critic=critic, n_priv_latent=priv, n_scan=0, history_len=10))
        self.policy_obs_shape, self.critic_obs_shape = (10,frame), (critic,)
        self.cost_k_values = torch.full((1,2), .1)
        self.cost_d_values_tensor = torch.ones(1,1,2)

    def get_observations(self):
        return torch.randn(8,*self.policy_obs_shape)

    reset = get_observations

    def get_privileged_observations(self):
        return torch.randn(8,*self.critic_obs_shape)

    def step(self, actions):
        return (self.get_observations(), self.get_privileged_observations(), torch.rand(8),
                torch.rand(8,2), torch.zeros(8, dtype=torch.bool), {})


@unittest.skipUnless(HAS_TORCH, "需 torch 和 tensorboard 才做真实 NP3O 更新")
class Smoke(unittest.TestCase):
    def setUp(self):
        quiet = patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def cycle(self, robot):
        src = SOURCE/"ddt_lab/tasks/manager_based/locomotion/agents/np3o_cfg.py"
        cfg = runpy.run_path(str(src))["base_np3o_runner_cfg"]()
        cfg["runner"].update(save_interval=1, num_steps_per_env=4)
        cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
        env = Inputs(robot=="d1")
        settings = dict(read(ROOT/"experiment.json"), robot=robot, envs=8, iterations=2)
        plan = build(settings)
        with tempfile.TemporaryDirectory() as tmp, patch("ddt_lab.algorithms.np3o.runner._console_write"):
            out = Path(tmp)
            dump(out/"plan.json", plan)
            trainer = OnConstraintPolicyRunner(env, cfg, str(out))
            trainer.identity = plan["identity"]
            before = next(trainer.alg.actor_critic.parameters()).detach().clone()
            try:
                trainer.learn(2, init_at_random_ep_len=True)
            finally:
                if trainer.writer:
                    trainer.writer.close()
            self.assertFalse(torch.equal(before, next(trainer.alg.actor_critic.parameters())))
            ck = out/"model_2.pt"
            self.assertEqual(previous(ck)[2], 2)
            self.assertEqual(previous(out/"model_1.pt")[2], 1)
            x = env.get_observations()
            observed = trainer.get_inference_policy()(x)
            self.assertTrue(torch.isfinite(observed).all())
            self.assertEqual(tuple(observed.shape), (8, env.num_actions))
            copy = OnConstraintPolicyRunner(env, cfg)
            copy.identity = "different"
            with self.assertRaises(ValueError):
                copy.load(ck)
            copy.identity = trainer.identity
            copy.load(ck)
            self.assertTrue(torch.equal(observed, copy.get_inference_policy()(x)))
            self.assertTrue(torch.equal(trainer.alg.k_value, copy.alg.k_value))
            self.assertEqual(copy.alg.learning_rate, trainer.alg.learning_rate)
            self.assertEqual(copy.alg.actor_critic.critic_obs_normalizer.count,
                             trainer.alg.actor_critic.critic_obs_normalizer.count)
            self.assertTrue(copy.alg.optimizer.state)
            copy.learn(1)
            self.assertEqual(copy.current_learning_iteration, 3)
            with ck.open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                previous(ck)

    def test_d1_cycle(self):
        self.cycle("d1")

    def test_d1h_cycle(self):
        self.cycle("d1h")

    def test_evaluation_no_second_chance(self):
        class Env:
            device = "cpu"
            num_envs = 3
            def reset(self):
                self.t = 0
                self.unwrapped = NS(command_manager=NS(get_command=lambda _:torch.tensor([[.4,0.,0.]]*3)),
                    scene={"robot":NS(data=NS(root_lin_vel_b=torch.tensor([[.4,0.,0.],[.4,0.,0.],[.6,0.,0.]])))})
                return torch.zeros(3,1)
            def step(self, act):
                self.t += 1
                return act,None,None,None,torch.tensor([False,self.t==5,False]),{}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            evaluate(NS(get_inference_policy=lambda:lambda x:x), Env(), out, .01, 42)
            data = read(out/"metrics.json")
            self.assertEqual((data["steps"],data["no_reset"],data["successes"]),(500,2,1))
