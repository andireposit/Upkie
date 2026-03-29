from multiprocessing import freeze_support
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import math

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize


XML_PATH = "upkie_contactless.xml"
MAX_EPISODE_STEPS = 1000
N_ENVS = 6
TOTAL_TIMESTEPS = 3_000_000


class UpkieBalanceEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str = XML_PATH,
        frame_skip: int = 10,
        render_mode: Optional[str] = None,
        action_scale: float = 0.1,
        reset_noise_scale: float = 0.003,
        healthy_z_range: Tuple[float, float] = (0.30, 0.75),
        max_tilt_radians: float = 0.6,
    ):
        super().__init__()
        self.xml_path = str(Path(xml_path).expanduser().resolve())
        self.frame_skip = frame_skip
        self.render_mode = render_mode
        self.action_scale = action_scale
        
        #self.applied_action = np.zeros(self.model.nu, dtype=np.float64)
        #self.action_filter_alpha = 0.12
        
        self.reset_noise_scale = reset_noise_scale
        self.healthy_z_range = healthy_z_range
        self.max_tilt_radians = max_tilt_radians

        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        self.applied_action = np.zeros(self.model.nu, dtype=np.float64)
        self.action_filter_alpha = 0.9

        self.nominal_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "nominal")
        if self.nominal_key_id == -1:
            raise ValueError("Keyframe 'nominal' not found in XML")

        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        if self.torso_body_id == -1:
            raise ValueError("Body 'torso' not found in XML")

        self.joint_names = [
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_wheel",
            "right_wheel",
        ]
        self.actuator_names = [
            "left_hip_motor",
            "right_hip_motor",
            "left_knee_motor",
            "right_knee_motor",
            "left_wheel_motor",
            "right_wheel_motor",
        ]

        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.joint_names]
        self.actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in self.actuator_names]

        if any(jid == -1 for jid in self.joint_ids):
            raise ValueError("One or more named joints were not found in XML")
        if any(aid == -1 for aid in self.actuator_ids):
            raise ValueError("One or more named actuators were not found in XML")

        self.joint_qpos_adr = [self.model.jnt_qposadr[jid] for jid in self.joint_ids]
        self.joint_dof_adr = [self.model.jnt_dofadr[jid] for jid in self.joint_ids]

        self.ctrl_low = np.full(self.model.nu, -1.0, dtype=np.float32)
        self.ctrl_high = np.full(self.model.nu, 1.0, dtype=np.float32)
        self.action_space = spaces.Box(low=self.ctrl_low, high=self.ctrl_high, dtype=np.float32)

        self.nominal_qpos = self.model.key_qpos[self.nominal_key_id].copy()
        self.nominal_qvel = self.model.key_qvel[self.nominal_key_id].copy()
        self.nominal_ctrl = self.model.key_ctrl[self.nominal_key_id].copy()
        self.nominal_joint_q = np.array([self.nominal_qpos[idx] for idx in self.joint_qpos_adr], dtype=np.float64)

        self.symmetry_sign = np.array([-1.0, -1.0], dtype=np.float64)

        self.prev_action = np.zeros(self.model.nu, dtype=np.float64)

        obs_dim = self._get_obs().shape[0]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.renderer = None
        self.viewer = None

    def _quat_to_euler_xyz(self, quat_wxyz: np.ndarray) -> np.ndarray:
        w, x, y, z = quat_wxyz

        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (w * y - z * x)
        sinp = np.clip(sinp, -1.0, 1.0)
        pitch = math.asin(sinp)

        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return np.array([roll, pitch, yaw], dtype=np.float64)

    def _get_torso_pose(self):
        qpos = self.data.qpos
        base_pos = qpos[0:3].copy()
        base_quat = qpos[3:7].copy()
        euler = self._quat_to_euler_xyz(base_quat)
        return base_pos, base_quat, euler

    def _get_joint_state(self):
        joint_q = np.array([self.data.qpos[idx] for idx in self.joint_qpos_adr], dtype=np.float64)
        joint_dq = np.array([self.data.qvel[idx] for idx in self.joint_dof_adr], dtype=np.float64)
        return joint_q, joint_dq

    def _get_obs(self):
        base_pos, base_quat, euler = self._get_torso_pose()
        joint_q, joint_dq = self._get_joint_state()
        joint_err = joint_q - self.nominal_joint_q
        base_linvel = self.data.qvel[0:3].copy()
        base_angvel = self.data.qvel[3:6].copy()

        obs = np.concatenate(
            [
                base_pos,
                base_quat,
                euler,
                base_linvel,
                base_angvel,
                joint_q,
                joint_dq,
                joint_err,
                self.data.ctrl.copy(),
                self.prev_action.copy(),
            ]
        )
        return obs.astype(np.float32)

    def _apply_action(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        action = np.clip(action, -1.0, 1.0)

        self.applied_action = self.action_filter_alpha * action + (1 - self.action_filter_alpha) * self.applied_action

        ctrl = np.zeros(self.model.nu, dtype=np.float64)
        for i, aid in enumerate(self.actuator_ids):
            gear = float(self.model.actuator_gear[aid, 0])
            torque_limit = float(self.model.jnt_actfrcrange[self.joint_ids[i], 1])
            ctrl_limit = torque_limit / max(abs(gear), 1e-6)
            ctrl[i] = self.applied_action[i] * ctrl_limit * self.action_scale

        self.data.ctrl[:] = ctrl

    def _reward_terms(self, action: np.ndarray):
        base_pos, _, euler = self._get_torso_pose()
        joint_q, joint_dq = self._get_joint_state()
        joint_err = joint_q - self.nominal_joint_q
        base_linvel = self.data.qvel[0:3]
        base_angvel = self.data.qvel[3:6]

        roll, pitch, yaw = euler
        upright = math.exp(-8.0 * (roll * roll + pitch * pitch))

        height_target = float(self.nominal_qpos[2])
        height = math.exp(-80.0 * (base_pos[2] - height_target) ** 2)

        xy_center = math.exp(-8.0 * (base_pos[0] ** 2 + base_pos[1] ** 2))
        planar_vel_sq = float(base_linvel[0] ** 2 + base_linvel[1] ** 2)
        low_planar_vel = math.exp(-3.0 * planar_vel_sq)
        low_vertical_vel = math.exp(-1.5 * float(base_linvel[2] ** 2))
        low_spin = math.exp(-0.35 * float(np.dot(base_angvel, base_angvel)))
        yaw_pen = math.exp(-4.0 * yaw * yaw)
        yaw_rate_pen = math.exp(-0.8 * float(base_angvel[2] ** 2))

        posture_nominal = math.exp(-6.0 * float(np.dot(joint_err, joint_err)))

        hip_err = joint_q[0] - self.symmetry_sign[0] * joint_q[1]
        knee_err = joint_q[2] - self.symmetry_sign[1] * joint_q[3]
        wheel_speed_err = joint_dq[4] - joint_dq[5]
        leg_symmetry = math.exp(-10.0 * (hip_err * hip_err + knee_err * knee_err))
        wheel_symmetry = math.exp(-1.5 * wheel_speed_err * wheel_speed_err)

        joint_speed_pen = math.exp(-0.02 * float(np.dot(joint_dq, joint_dq)))

        action = np.asarray(action, dtype=np.float64)
        action_effort = float(np.dot(action, action))
        action_rate = action - self.prev_action
        action_smoothness = math.exp(-5.0 * float(np.dot(action_rate, action_rate)))
        effort_penalty = -0.01 * action_effort

        alive = 1.0

        reward = (
            3.0 * upright
            + 2.0 * height
            + 1.5 * xy_center
            + 1.2 * posture_nominal
            + 1.5 * leg_symmetry
            + 0.4 * wheel_symmetry
            + 0.8 * low_planar_vel
            + 0.2 * low_vertical_vel
            + 0.35 * low_spin
            + 0.35 * yaw_pen
            + 0.2 * yaw_rate_pen
            + 0.2 * joint_speed_pen
            + 5 * action_smoothness
            + effort_penalty
            + alive
        )

        return {
            "reward": reward,
            "upright": upright,
            "height": height,
            "xy_center": xy_center,
            "low_planar_vel": low_planar_vel,
            "low_vertical_vel": low_vertical_vel,
            "low_spin": low_spin,
            "yaw_pen": yaw_pen,
            "yaw_rate_pen": yaw_rate_pen,
            "posture_nominal": posture_nominal,
            "leg_symmetry": leg_symmetry,
            "wheel_symmetry": wheel_symmetry,
            "joint_speed_pen": joint_speed_pen,
            "action_smoothness": action_smoothness,
            "effort_penalty": effort_penalty,
            "alive": alive,
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "torso_z": float(base_pos[2]),
            "planar_vel": math.sqrt(planar_vel_sq),
            "hip_err": float(hip_err),
            "knee_err": float(knee_err),
            "wheel_speed_err": float(wheel_speed_err),
        }

    def _is_healthy(self):
        base_pos, _, euler = self._get_torso_pose()
        roll, pitch, _ = euler
        min_z, max_z = self.healthy_z_range
        z_ok = min_z <= base_pos[2] <= max_z
        tilt_ok = abs(roll) <= self.max_tilt_radians and abs(pitch) <= self.max_tilt_radians
        return z_ok and tilt_ok

    def _reset_to_nominal(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.nominal_key_id)
        self.data.ctrl[:] = self.nominal_ctrl

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self._reset_to_nominal()

        qpos_noise = self.np_random.uniform(
            low=-self.reset_noise_scale,
            high=self.reset_noise_scale,
            size=self.model.nq,
        )
        qvel_noise = self.np_random.uniform(
            low=-self.reset_noise_scale,
            high=self.reset_noise_scale,
            size=self.model.nv,
        )

        qpos_noise[0] *= 0.2
        qpos_noise[1] *= 0.2
        qpos_noise[2] *= 0.1
        qpos_noise[3:7] *= 0.05

        self.data.qpos[:] = self.nominal_qpos + qpos_noise
        self.data.qvel[:] = self.nominal_qvel + qvel_noise
        self.data.ctrl[:] = self.nominal_ctrl
        self.prev_action[:] = 0.0
        #self.prev_action[:] = 0.0
        self.applied_action[:] = 0.0

        mujoco.mj_forward(self.model, self.data)
        obs = self._get_obs()
        info = self._reward_terms(np.zeros(self.model.nu, dtype=np.float64))
        return obs, info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        self._apply_action(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward_info = self._reward_terms(action)
        reward = reward_info["reward"]
        terminated = not self._is_healthy()
        truncated = False
        info = reward_info
        self.prev_action = action.copy()

        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()
            return None

        if self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=480, width=640)
            self.renderer.update_scene(self.data)
            return self.renderer.render()

        return None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
            self.viewer = None
