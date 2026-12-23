from common import matplotlib,plt,gym,np,Path


#cho mathplotlib vẽ vào bộ nhớ
matplotlib.use("Agg") 


def run_random(name, episodes=100, seed=0):
    if episodes < 1:
        raise ValueError("episodes must be >= 1")

    env = gym.make(name)
    #trả về seed của môi trường
    env.action_space.seed(seed)

    #tạo mảng lưu kết quả của các lượt chơi, tối đa là n = episodes
    rewards = np.zeros(episodes)

    for i in range(episodes):
        env.reset(seed=seed if i == 0 else None)
        done = False
        while not done:
            action = env.action_space.sample()
            #trả về observataion,reward,terminated,truncated,info
            observation, reward, terminated, truncated, info = env.step(action)
            rewards[i] += reward
            done = terminated or truncated
    env.close()
    return rewards

def plot_learning_curve(curves, path):
    fig, axes = plt.subplots(len(curves), 1, figsize=(8, 4 * len(curves)), squeeze=False)

    for ax, (name, rewards) in zip(axes[:, 0], curves.items()):
        x = np.arange(1, len(rewards) + 1)
        average = np.cumsum(rewards) / x  
        ax.plot(x, rewards, alpha=0.4, label="Episode reward")
        ax.plot(x, average, label="Average reward")
        ax.set_title(name)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total reward")
        ax.legend()

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    curves = {name: run_random(name) for name in ["CartPole-v1", "MountainCar-v0"]}

    for name, rewards in curves.items():
        print(f"{name}: mean = {rewards.mean():.2f}, "
              f"min = {rewards.min():.0f}, max = {rewards.max():.0f}")

    output = Path(__file__).resolve().parent.parent / "results" / "random_learning_curve.png"
    plot_learning_curve(curves, output)
    print("Saved:", output)