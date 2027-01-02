"""Demo trực quan CartPole-v1: so sánh Random Agent, Value Iteration và Policy Iteration.

Hai cách dùng:
- Mở cửa sổ xem trực tiếp:  python src/demo.py
- Xuất GIF gửi nhóm xem:    python src/demo.py --save-gif results/demo_cartpole.gif
"""

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from discretize import discretize
from model import build_model, collect_transitions
from policy_iteration import policy_iteration
from value_iteration import value_iteration

ENV_NAME = "CartPole-v1"
GAMMA = 0.99
TOL = 1e-6


def solve_policies(samples=10_000, bins=10, seed=0):
    """Thu mẫu, dựng MDP rồi giải cả Value Iteration và Policy Iteration.

    Input: samples (số episode thu mẫu), bins (số bins mỗi chiều), seed (int).
    Output: (vi_policy, pi_policy, vi_info, pi_info).
    """
    print(f"Đang thu {samples:,} episodes (seed={seed}) và dựng MDP ({bins} bins)...")
    t0 = time.perf_counter()
    transitions = collect_transitions(episodes=samples, seed=seed)
    model = build_model(transitions, bins=bins)
    print(f"Xong trong {time.perf_counter() - t0:.2f}s ({len(transitions['action']):,} transitions).")

    vi_policy, _, vi_info = value_iteration(model, gamma=GAMMA, tol=TOL)
    pi_policy, _, pi_info = policy_iteration(model, gamma=GAMMA, tol=TOL)
    print(f"  VI: iters={vi_info['iters']}, {vi_info['sec']:.3f}s")
    print(f"  PI: iters={pi_info['iters']}, eval_sweeps={pi_info['eval_sweeps']}, {pi_info['sec']:.3f}s")
    return vi_policy, pi_policy, vi_info, pi_info


def set_window_title(text):
    """Đặt tiêu đề cửa sổ pygame nếu cửa sổ đang mở."""
    try:
        import pygame

        if pygame.display.get_init():
            pygame.display.set_caption(text)
    except Exception:
        pass


def run_live_demo(agents, bins, episodes=2, seed=0, step_delay=0.02, wobble=0.0, wobble_every=30):
    """Mở cửa sổ CartPole-v1 chạy lần lượt từng agent để trình chiếu trực tiếp.

    Input:
    - agents: list các tuple (tên hiển thị, policy hoặc None nếu Random).
    - bins: số bins mỗi chiều để rời rạc hóa observation.
    - episodes: số episode chạy cho mỗi agent.
    - seed: seed cho action_space của Random Agent.
    - step_delay: nghỉ thêm mỗi bước (giây) cho dễ nhìn.
    - wobble: độ lớn cú gió đẩy (rad/s) để thấy cột lắc lư; mặc định 0 (giữ đúng vật lý chuẩn).
    - wobble_every: chu kỳ bước giữa các cú gió đẩy khi wobble > 0.
    Output: dict {tên agent: list reward từng episode}.
    """
    summary = {}
    for label, policy in agents:
        print(f"\n=== {label} ===")
        env = gym.make(ENV_NAME, render_mode="human")
        env.action_space.seed(seed)
        rewards = []
        try:
            for ep in range(episodes):
                obs, _ = env.reset(seed=1_000_000 + ep)
                wobble_rng = np.random.default_rng(100 + ep)
                done = False
                steps = 0
                total_reward = 0.0

                while not done:
                    if wobble > 0 and policy is not None and steps > 0 and steps % wobble_every == 0:
                        direction = float(wobble_rng.choice([-1.0, 1.0]))
                        state_arr = np.array(env.unwrapped.state, dtype=np.float64)
                        state_arr[3] += direction * wobble
                        env.unwrapped.state = state_arr
                        obs = state_arr.astype(np.float32)

                    set_window_title(f"{ENV_NAME} | {label} | Ep {ep + 1}/{episodes} | Step {steps}")
                    if policy is None:
                        action = env.action_space.sample()
                    else:
                        state = int(discretize(obs.reshape(1, -1), bins=bins)[0])
                        action = int(policy[state])

                    obs, reward, terminated, truncated, _ = env.step(action)
                    total_reward += float(reward)
                    steps += 1
                    done = terminated or truncated
                    if step_delay > 0:
                        time.sleep(step_delay)

                rewards.append(total_reward)
                print(f"  Episode {ep + 1}/{episodes}: reward = {total_reward:.0f} ({steps} bước)")
                time.sleep(0.5)
        finally:
            env.close()
        summary[label] = rewards
    return summary


def save_comparison_gif(agents, bins, out_path, eval_seed=1_000_000, action_seed=0, frame_stride=2, fps=25):
    """Xuất ảnh động GIF đặt 3 agent cạnh nhau trên cùng seed xuất phát để gửi nhóm xem.

    Input:
    - agents: list các tuple (tên, policy hoặc None).
    - bins: số bins mỗi chiều để rời rạc hóa observation.
    - out_path: đường dẫn file GIF đầu ra.
    - eval_seed: seed reset môi trường (cả 3 agent xuất phát từ cùng trạng thái).
    - action_seed: seed cho Random Agent.
    - frame_stride: lấy 1 khung mỗi `frame_stride` bước để file GIF gọn nhẹ.
    - fps: tốc độ phát của GIF (khung/giây).
    Output: dict {tên agent: reward cuối cùng}.
    """
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    panel_w, panel_h = 360, 240
    header_h = 44
    gap = 8
    canvas_w = len(agents) * panel_w + (len(agents) - 1) * gap
    canvas_h = panel_h + header_h

    # Dùng font DejaVu Sans đi kèm matplotlib để hiển thị đúng tiếng Việt trên cả Windows và macOS
    bold_font_path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold")
    )
    regular_font_path = font_manager.findfont("DejaVu Sans")
    font_title = ImageFont.truetype(bold_font_path, 14)
    font_sub = ImageFont.truetype(regular_font_path, 12)

    envs = []
    obs_list = []
    done_list = []
    steps_list = []
    last_frames = []

    for label, policy in agents:
        env = gym.make(ENV_NAME, render_mode="rgb_array")
        env.action_space.seed(action_seed)
        obs, _ = env.reset(seed=eval_seed)
        envs.append(env)
        obs_list.append(obs)
        done_list.append(False)
        steps_list.append(0)
        last_frames.append(Image.fromarray(env.render()).resize((panel_w, panel_h), Image.Resampling.LANCZOS))

    colors = [(200, 65, 65), (45, 110, 190), (225, 130, 35)]
    frames = []
    step_idx = 0

    def status_label(steps):
        """Trả nhãn kết thúc phù hợp: đủ 500 bước là thành công, ít hơn là bị đổ."""
        return f"Đủ {steps} bước" if steps >= 500 else f"Đổ sau {steps} bước"

    def compose_frame():
        canvas = Image.new("RGB", (canvas_w, canvas_h), (242, 244, 248))
        draw = ImageDraw.Draw(canvas)
        for i, (label, _) in enumerate(agents):
            x = i * (panel_w + gap)
            bar_color = colors[i % len(colors)]
            draw.rectangle([x, 0, x + panel_w - 1, header_h - 1], fill=bar_color)
            draw.text((x + 10, 6), label, fill=(255, 255, 255), font=font_title)
            status = status_label(steps_list[i]) if done_list[i] else f"Đang chạy: {steps_list[i]} bước"
            draw.text((x + 10, 25), status, fill=(245, 245, 245), font=font_sub)

            panel = last_frames[i].copy()
            if done_list[i]:
                # Làm mờ nhẹ panel của agent đã kết thúc để nổi bật sự chênh lệch
                overlay = Image.new("RGB", (panel_w, panel_h), (255, 255, 255))
                panel = Image.blend(panel, overlay, alpha=0.45)
                pd = ImageDraw.Draw(panel)
                msg = status_label(steps_list[i])
                bbox = pd.textbbox((0, 0), msg, font=font_title)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                bx = (panel_w - tw) // 2
                by = 28
                pd.rectangle([bx - 16, by - 8, bx + tw + 16, by + th + 10], fill=bar_color)
                pd.text((bx, by), msg, fill=(255, 255, 255), font=font_title)
            canvas.paste(panel, (x, header_h))
        return canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT)

    try:
        frames.append(compose_frame())
        while not all(done_list):
            for i, (_, policy) in enumerate(agents):
                if done_list[i]:
                    continue
                if policy is None:
                    action = envs[i].action_space.sample()
                else:
                    state = int(discretize(obs_list[i].reshape(1, -1), bins=bins)[0])
                    action = int(policy[state])

                obs, _, terminated, truncated, _ = envs[i].step(action)
                obs_list[i] = obs
                steps_list[i] += 1
                done_list[i] = terminated or truncated
                last_frames[i] = Image.fromarray(envs[i].render()).resize((panel_w, panel_h), Image.Resampling.LANCZOS)

            step_idx += 1
            if step_idx % frame_stride == 0 or all(done_list):
                frames.append(compose_frame())

        # Giữ khung cuối khoảng 1.5s để người xem kịp đọc điểm trước khi lặp lại
        frames.extend([frames[-1]] * int(fps * 1.5))
    finally:
        for env in envs:
            env.close()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(20, int(1000 / fps))
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    size_kb = out.stat().st_size / 1024
    print(f"\nĐã lưu GIF: {out} ({len(frames)} frames, {size_kb:.0f} KB)")
    return {label: float(steps_list[i]) for i, (label, _) in enumerate(agents)}


def main():
    """Điểm vào chính: chạy demo trực tiếp bằng cửa sổ hoặc xuất GIF so sánh."""
    sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Demo CartPole-v1: Random vs Value Iteration vs Policy Iteration")
    parser.add_argument("--episodes", type=int, default=2, help="Số episode mỗi agent khi mở cửa sổ (mặc định: 2)")
    parser.add_argument("--bins", type=int, default=10, help="Số bins mỗi chiều (mặc định: 10)")
    parser.add_argument("--samples", type=int, default=10_000, help="Số episode thu mẫu dựng model (mặc định: 10000)")
    parser.add_argument("--seed", type=int, default=0, help="Seed dựng model (mặc định: 0)")
    parser.add_argument("--eval-seed", type=int, default=1_000_000, help="Seed episode xuất GIF (mặc định: 1000000)")
    parser.add_argument("--delay", type=float, default=0.02, help="Độ trễ mỗi bước khi mở cửa sổ (giây)")
    parser.add_argument(
        "--wobble",
        type=float,
        default=0.0,
        help="Độ mạnh gió đẩy (rad/s) khi mở cửa sổ; chỉ đẩy VI và PI, không đẩy Random (0 = vật lý chuẩn)",
    )
    parser.add_argument("--save-gif", type=str, default=None, help="Đường dẫn xuất GIF so sánh 3 agent cạnh nhau")
    args = parser.parse_args()

    vi_policy, pi_policy, _, _ = solve_policies(samples=args.samples, bins=args.bins, seed=args.seed)
    agents = [
        ("Random Agent", None),
        ("Value Iteration", vi_policy),
        ("Policy Iteration", pi_policy),
    ]

    if args.save_gif:
        scores = save_comparison_gif(
            agents, bins=args.bins, out_path=args.save_gif, eval_seed=args.eval_seed, action_seed=args.seed
        )
        print("\n=== Kết quả trong GIF (cùng seed xuất phát) ===")
        for label, score in scores.items():
            print(f"- {label:16s}: {int(score)} bước")
        return

    summary = run_live_demo(
        agents, bins=args.bins, episodes=args.episodes, seed=args.seed, step_delay=args.delay, wobble=args.wobble
    )
    print("\n=== Tóm tắt kết quả demo ===")
    for label, rewards in summary.items():
        print(f"- {label:16s}: mean = {np.mean(rewards):.1f} | từng episode = {[int(r) for r in rewards]}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nĐã dừng demo.")
