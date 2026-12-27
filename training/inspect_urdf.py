"""Optional static cross-check. Does not step a robot or change XML on disk."""
from xml.etree import ElementTree as ET
from .assets import ASSETS, names, urdf, verify


def inspect():
    import mujoco
    import numpy as np
    results = verify()
    for robot, meta in results.items():
        xml = ET.parse(ASSETS/urdf(robot)).getroot()
        # Keep fixed links for the mass comparison. STL files are checked separately.
        ET.SubElement(ET.SubElement(xml, "mujoco"), "compiler", fusestatic="false", discardvisual="true")
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        state = mujoco.MjData(model)
        if [model.joint(i).name for i in range(model.njnt)] != names(robot):
            raise ValueError("MuJoCo 导入后关节或顺序错误")
        state.qpos[:] = np.tile([0., .8, -1.5, 0.], model.nq//4)
        mujoco.mj_forward(model, state)
        if not np.isfinite(state.qacc).all() or abs(model.body_mass.sum()-meta["kg"]) > 1e-5:
            raise ValueError("MuJoCo 质量或前向计算异常")
        print(f"MuJoCo {mujoco.__version__} · {robot} · {model.njnt} 关节，"
              f"{model.ngeom} 碰撞几何，{model.body_mass.sum():.5f} kg，固定基座静态检查通过")
