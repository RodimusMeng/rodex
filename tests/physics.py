"""Offline, synthetic MuJoCo control and source-clock checks."""
from pathlib import Path
import sys
import unittest

if __name__ != "__main__" or len(sys.argv) != 2:
    raise SystemExit("Usage: python -IB tests/physics.py <worker-directory>")
sys.path.insert(0, str(Path(sys.argv.pop()).resolve() / "src"))
import mujoco as mj
import numpy as np

from agent_retarget.rua import humanlike_control, joint_control, probe_trace
from agent_retarget.rua.control_window import prefix_keys
from agent_retarget.rua.native_dynamics import same_source_operation


class SmokeTests(unittest.TestCase):
    def test_source_clock(self):
        clock = np.array([0., .2, .4])
        frames = np.arange(3)
        poses = np.repeat(np.eye(4)[None, None], len(clock), axis=0)
        poses[:, 0, 0, 3] = clock
        joints = np.zeros((3, 21, 3))
        joints[:, :, 0] = clock[:, None] + .1
        motion = dict(frame_ids=frames, relative_time_s=clock,
                      object_ids=["block"], object_transforms=poses)
        hand = dict(frame_ids=frames, right_joints=joints)
        track = humanlike_control.original_hand_track(motion, hand, "block", "right", clock)
        np.testing.assert_allclose(track["wrist_object_m"][:, 0], .1)
        with self.assertRaises(ValueError):
            humanlike_control.exact_indices(clock, [.5])

    def test_prefix(self):
        commands = np.zeros((8, 2))
        ticks = np.ones(8, dtype=int)
        before = prefix_keys("origin", commands, ticks, 8, 4)
        commands[5, 0] = .01
        after = prefix_keys("origin", commands, ticks, 8, 4)
        self.assertEqual(before[4], after[4])
        self.assertNotEqual(before[8], after[8])

    def test_source_identity(self):
        parent = dict(task_card_sha256="a", phases=[dict(name="grasp")])
        with_goal = dict(task_card_sha256="a", phases=[dict(name="grasp", object_goal={})])
        self.assertTrue(same_source_operation(parent, with_goal))
        self.assertFalse(same_source_operation(parent, dict(with_goal, task_card_sha256="b")))

    def test_motion_error(self):
        goal = np.array([[0., 0, 0, 1, 0, 0, 0]] * 2)
        pose = goal.copy()
        pose[1, 0] = .003
        result = probe_trace.pose_errors(np.array([0., .5]), pose, goal)
        self.assertAlmostEqual(result["position_m"]["peak"], .003)
        self.assertEqual(result["rotation_deg"]["peak"], 0.)

    def test_material_control(self):
        # A scalar slide with five named contact surfaces exercises the hand adapter.
        tips = "".join(
            f'<body name="right_{name}_DP" pos="0 {i * .02} 0">'
            f'<geom name="{name}" type="sphere" size=".005"/></body>'
            for i, name in enumerate(("thumb", "index", "middle", "ring", "pinky"))
        )
        model = mj.MjModel.from_xml_string(f"""
            <mujoco>
              <option gravity="0 0 0" timestep=".001"/>
              <worldbody>
                <body name="right_palm">
                  <joint name="slide" type="slide" axis="1 0 0" damping="10"/>
                  <geom name="palm" type="sphere" size=".01" mass=".1"/>
                  {tips}
                </body>
              </worldbody>
              <actuator><position name="drive" joint="slide" kp="200"/></actuator>
            </mujoco>""")
        data = mj.MjData(model)
        station = dict(hand_geom="thumb", local_m=[0., 0., 0.], target_world_m=[.005, 0., 0.])
        correction = joint_control.point_jacobian_correction(
            model, data.qpos.copy(), data.ctrl.copy(), actuators=["drive"], stations=[station])
        self.assertEqual(correction["physics_steps"], 0)
        data.ctrl[0] = correction["actuator_delta_from_parent"]["drive"]
        mj.mj_step(model, data, nstep=500)
        self.assertAlmostEqual(data.time, .5)
        self.assertAlmostEqual(data.qpos[0], .005, delta=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
