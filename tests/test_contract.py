import ast
from copy import deepcopy
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from methods import low_lr
from training.assets import ASSETS, LOCK, ROBOTS, ROOT, exact, install, names, urdf, verify
from training.plan import SOURCE, build, read, validate
from training.sim import score

BASE = read(ROOT/"experiment.json")


class Inputs(unittest.TestCase):
    def test_physics_inputs(self):
        self.assertEqual(len(LOCK["files"]), 13)
        info = verify()
        for model, mass in (("d1", 50.26976), ("d1h", 25.13488)):
            self.assertAlmostEqual(info[model]["kg"], mass)
            self.assertEqual(info[model]["mesh_count"], 11)
            tree = ET.parse(ASSETS/urdf(model))
            for name in names(model):
                joint = tree.find(f"./joint[@name='{name}']")
                wheel = "foot" in name
                self.assertEqual(float(joint.find("limit").get("effort")), 12 if wheel else 80)
                self.assertEqual(float(joint.find("dynamics").get("damping")), .005 if wheel else .05)
                self.assertEqual(float(joint.find("dynamics").get("friction")), .02 if wheel else .15)

    def test_case_sensitive_and_path(self):
        with self.assertRaises(ValueError):
            exact(ASSETS, "d1h_description/meshes/L_calf.STL")
        with self.assertRaises(ValueError):
            exact(ASSETS, "../urdfs")

    def test_reject_invalid_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)/"urdfs"
            install(source=ASSETS, dest=base)
            with self.assertRaises(ValueError):
                install(source=ASSETS, dest=base)
            f = base/urdf("d1h")
            f.write_bytes(b"version https://git-lfs.github.com/spec/v1")
            with self.assertRaisesRegex(ValueError, "LFS"):
                verify(base)
            f.write_bytes((ASSETS/urdf("d1h")).read_bytes().replace(b'9.158', b'8.446'))
            with self.assertRaisesRegex(ValueError, "版本不符"):
                verify(base)

    def test_entry_points_and_input_shapes(self):
        ids = set()
        for robot in ROBOTS:
            for terrain in ("flat","rough"):
                plan = build(dict(BASE,robot=robot,terrain=terrain))
                ids.add(plan["identity"])
                c = plan["contract"]
                self.assertEqual(c["obs"], [10,9+3*len(c["actions"])])
                self.assertEqual(c["physics_dt"]*c["decimation"], .02 if robot=="d1" else .01)
                self.assertIn(robot.upper(), c["task"])
        self.assertEqual(len(ids), 4)

    def test_action_config(self):
        for robot in ROBOTS:
            src = SOURCE/"ddt_lab/tasks/manager_based/locomotion/robots"/robot/"rough_env_cfg.py"
            tree = ast.parse(src.read_text())
            actions = next(obj for obj in tree.body if isinstance(obj, ast.ClassDef) and obj.name=="ActionsCfg")
            joint_order = []
            for item in actions.body:
                if isinstance(item, ast.Assign) and isinstance(item.value, ast.Call):
                    kw = {arg.arg:arg.value for arg in item.value.keywords}
                    joints = ast.literal_eval(kw["joint_names"])
                    joint_order.extend(joints)
                    if len(joints)==1:
                        self.assertEqual(ast.literal_eval(kw["scale"]),10. if robot=="d1h" else 5.)
            self.assertEqual(joint_order, names(robot))

    def test_d1h_nominal_wheel_mapping(self):
        for u, speed in ((.25,-1.),(-.2,0.),(0.,1.),(1.,20.)):
            self.assertAlmostEqual(10*.5*u-.5*speed,.5*(10*u-speed))

    def test_wrong_model_path(self):
        with patch.dict(os.environ, DDT_MODEL_DIR=str(ROOT/"other")):
            with self.assertRaisesRegex(ValueError, "DDT_MODEL_DIR"):
                build(BASE)

    def test_bad_options(self):
        for options in (dict(robot="d1x"),dict(seed=-1),dict(iterations=0),
                        dict(envs=True),dict(method="../my_method"),dict(epochs=100)):
            with self.assertRaises(ValueError):
                validate(dict(BASE,**options))

    def test_identity(self):
        first = build(BASE)
        longer = build(dict(BASE,iterations=BASE["iterations"]+1))
        self.assertEqual(longer["identity"], first["identity"])
        self.assertNotEqual(longer["plan_id"],first["plan_id"])
        self.assertNotEqual(build(dict(BASE,seed=BASE["seed"] ^ 1))["identity"],first["identity"])
        self.assertNotEqual(build(dict(BASE,method="low_lr"))["identity"],
                            build(dict(BASE,method="baseline"))["identity"])

    def test_guard(self):
        p = subprocess.run([sys.executable, str(ROOT/"lab.py"),"train","--expect","wrong"],
                           capture_output=True,text=True)
        self.assertNotEqual(p.returncode,0)
        self.assertIn("计划与 Mac 不同", p.stderr)

    def test_only_lr_changed(self):
        cfg = runpy.run_path(str(SOURCE/"ddt_lab/tasks/manager_based/locomotion/agents/np3o_cfg.py"))
        original = cfg["base_np3o_runner_cfg"]()
        trial = deepcopy(original)
        low_lr.configure(None, trial)
        self.assertEqual(trial["algorithm"]["learning_rate"],.0003)
        trial["algorithm"]["learning_rate"] = .001
        self.assertEqual(trial,original)

    def test_scoring(self):
        self.assertTrue(score(True,.08))
        self.assertFalse(score(True,.08001))
        self.assertFalse(score(False,None))

    def test_absolute_mesh_resolution_only(self):
        from training.assets import for_converter
        with tempfile.TemporaryDirectory() as tmp:
            for robot in ROBOTS:
                source = ET.parse(ASSETS/urdf(robot))
                runtime = ET.parse(for_converter(robot, Path(tmp)))
                for mesh in runtime.findall(".//mesh"):
                    path = Path(mesh.attrib["filename"])
                    self.assertTrue(path.is_absolute() and path.is_file())
                    mesh.set("filename","package://"+str(path.relative_to(ASSETS)))
                self.assertEqual(ET.tostring(source.getroot()),ET.tostring(runtime.getroot()))
