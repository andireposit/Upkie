import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gymnasium.wrappers import TimeLimit

from env import UpkieBalanceEnv


MAX_EPISODE_STEPS = 10000

JOINT_NAMES = [
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_wheel",
    "right_wheel",
]


def make_env():
    def _init():
        env = UpkieBalanceEnv(render_mode="human")
        env = TimeLimit(env, max_episode_steps=MAX_EPISODE_STEPS)
        return env
    return _init


if __name__ == "__main__":
    eval_env = DummyVecEnv([make_env()])
    eval_env = VecNormalize.load("ppo_upkie_vecnormalize.pkl", eval_env)

    eval_env.training = False
    eval_env.norm_reward = False

    model = PPO.load("ppo_upkie_parallel")

    obs = eval_env.reset()

    base_env = eval_env.venv.envs[0].unwrapped

    dt = base_env.model.opt.timestep * base_env.frame_skip

    time_history = []
    torque_history = {name: [] for name in JOINT_NAMES}

    t = 0.0
    episode_count = 0
    max_episodes_to_record = 1

    while episode_count < max_episodes_to_record:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = eval_env.step(action)

        qfrc_actuator = base_env.data.qfrc_actuator.copy()

        for joint_name, dof_adr in zip(JOINT_NAMES, base_env.joint_dof_adr):
            torque_history[joint_name].append(float(qfrc_actuator[dof_adr]))

        time_history.append(t)
        t += dt

        if done[0]:
            env_info = info[0]
            is_truncated = env_info.get("TimeLimit.truncated", False)

            if is_truncated:
                print(f"Episode {episode_count + 1}: Truncated at time limit.")
            else:
                print(f"Episode {episode_count + 1}: Terminated due to failure.")

            episode_count += 1

    plt.figure(figsize=(12, 7))
    for joint_name in JOINT_NAMES:
        plt.plot(time_history, torque_history[joint_name], label=joint_name)

    plt.xlabel("Time (s)")
    plt.ylabel("Joint torque / actuator generalized force")
    plt.title("Upkie joint torque vs time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()