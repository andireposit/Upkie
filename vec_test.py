from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gymnasium.wrappers import TimeLimit

from env import UpkieBalanceEnv


MAX_EPISODE_STEPS = 10000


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

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = eval_env.step(action)

        if done[0]:
            # 'info' is an array of dictionaries. We want the info for environment 0.
            env_info = info[0]
            
            # The TimeLimit wrapper automatically injects the "TimeLimit.truncated" key 
            # into the info dict if the episode ends due to the step limit.
            is_truncated = env_info.get("TimeLimit.truncated", False)

            if is_truncated:
                print("Episode Truncated: Reached the 1000-step time limit. Auto-resetting...")
            else:
                print("Episode Terminated: The robot fell or failed. Auto-resetting...")
            
            # Note: We do NOT call eval_env.reset() here! 
            # The 'obs' variable already contains the first frame of the new episode.