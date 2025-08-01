"""Quick‑start script to run pure TD3 on the UAV‑IoT environment.

Example:
    $ python train_td3.py --episodes 2
"""

import argparse
import numpy as np
from UAV import Environment
from td3_policy import TD3, ReplayBuffer
from revised_state_and_reward import revise_state, intrinsic_reward

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--max_steps', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--start_timesteps', type=int, default=5_000,
                        help="Steps using random policy before TD3 kicks in")
    parser.add_argument('--expl_noise', type=float, default=0.1)
    args = parser.parse_args()

    env = Environment()
    # Determine state dimension after augmenting with engineered features
    state_dim = revise_state(env.reset()).shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    policy = TD3(state_dim, action_dim, max_action)

    replay_buffer = ReplayBuffer(state_dim, action_dim)

    total_timesteps = 0

    lambda1, lambda2 = 1.0, 0.0  # weights for extrinsic and intrinsic rewards

    for episode in range(args.episodes):
        raw_state = env.reset()
        state = revise_state(raw_state)
        episode_reward = 0.0

        for t in range(args.max_steps):
            if total_timesteps < args.start_timesteps:
                action = env.action_space.sample()
            else:
                action = policy.select_action(state)
                action += np.random.normal(0, args.expl_noise,
                                           size=action_dim)
                action = np.clip(action, -max_action, max_action)

            next_state_raw, main_reward, done, info = env.step(action)
            next_state = revise_state(next_state_raw)
            intr_reward = intrinsic_reward(next_state)
            reward = lambda1 * main_reward + lambda2 * intr_reward
            print("===TD3===mainreward:", main_reward, "intrinsicreward:", intr_reward, "finalreward:", reward, "lambda1=",lambda1,"lambda2=", lambda2)

            replay_buffer.add(state, action, next_state, reward, float(done))
            state = next_state
            episode_reward += reward
            total_timesteps += 1

            if replay_buffer.size >= args.batch_size:
                policy.train(replay_buffer, args.batch_size)

            if done:
                break

        print(f"Episode {episode+1}: reward = {episode_reward:.2f}")

    print("Training finished.")


if __name__ == "__main__":
    main()
