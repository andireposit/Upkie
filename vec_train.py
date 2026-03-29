from multiprocessing import freeze_support

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
from gymnasium.wrappers import TimeLimit

from env import UpkieBalanceEnv


MAX_EPISODE_STEPS = 1000
N_ENVS = 6
TOTAL_TIMESTEPS = 1_000_000

def make_env(rank: int, max_episode_steps: int = MAX_EPISODE_STEPS):
    def _init():
        env = UpkieBalanceEnv(render_mode=None)
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
        env = Monitor(env)
        env.reset(seed=1000 + rank)
        return env
    return _init


if __name__ == "__main__":
    freeze_support()

    print("Checking single environment first...")
    test_env = UpkieBalanceEnv(render_mode=None)
    test_env = TimeLimit(test_env, max_episode_steps=MAX_EPISODE_STEPS)
    check_env(test_env)
    test_env.close()

    print(f"Starting parallel training with {N_ENVS} environments...")

    vec_env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)])
    vec_env = VecMonitor(vec_env)
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=341,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.00,
        #policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log="./upkie_tb_parallel13/",
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        tb_log_name="ppo_upkie_balance_parallel",
    )

    model.save("ppo_upkie_parallel13")
    vec_env.save("ppo_upkie_vecnormalize13.pkl")
    vec_env.close()

    print("Training finished!")