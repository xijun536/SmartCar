from time import time,sleep
import mujoco
from mujoco.viewer import launch_passive

model = mujoco.MjModel.from_xml_path("3dmodel/scene.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep
with launch_passive(model, data) as viewer:
    while viewer.is_running():
        start = time()
        mujoco.mj_step(model, data)
        viewer.sync()
        time_until_next_step = dt - (time() - start)
        if time_until_next_step > 0:
            sleep(time_until_next_step)


