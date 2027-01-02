"""Quay video demo: agent chưa học, rồi Q-learning và SARSA chơi cạnh nhau ở cùng điều kiện."""
import json
import sys
from itertools import zip_longest
from pathlib import Path

import numpy as np

import config
from env_info import make_env
from evaluate import run_many
from policy import epsilon_greedy

FPS = 30  # Số khung hình mỗi giây của video
SIZE = (1280, 720)  # Kích thước video (rộng, cao)
BOARD = 500  # Cạnh của bản đồ trên màn hình, tính bằng pixel
TRAIN_SEED = config.SEEDS[0]  # Chốt trước seed đầu tiên, không chọn seed cho kết quả đẹp
PLAY_SEED = TRAIN_SEED + 1000  # Giống evaluate.run_one: video chiếu đúng các ván đánh giá đầu tiên
NAMES = {"q_learning": "Q-learning", "sarsa": "SARSA"}  # Tên hiện trên màn hình
COLORS = {"Agent chưa học": "#6b7280", "Q-learning": "#2563eb", "SARSA": "#ea580c"}  # Cùng màu với learning curve

RESULTS = Path(__file__).resolve().parents[1] / "results"  # Nơi main.py ghi số liệu và cũng là nơi lưu video

# Mỗi cảnh: map, băng trơn, số ván, số khung hình cho một bước (càng nhỏ càng nhanh), tiêu đề, giải thích
SCENES = [
    ("4x4", True, 5, 8, "Cảnh 1: Agent chưa học", "Map 4x4, băng trơn. Agent đi ngẫu nhiên."),
    ("4x4", False, 2, 20, "Cảnh 2: Map 4x4, băng không trơn", "Cả hai cùng tìm được đường ngắn nhất: 6 bước."),
    ("4x4", True, 5, 4, "Cảnh 3: Map 4x4, băng trơn", "Mỗi bước có thể trượt sang hướng khác, nên vẫn có ván thua."),
    ("8x8", False, 2, 12, "Cảnh 4: Map 8x8, băng không trơn", "Cả hai cùng tìm được đường ngắn nhất: 14 bước."),
    ("8x8", True, 4, 2, "Cảnh 5: Map 8x8, băng trơn (tua nhanh)", "Bản đồ lớn hơn, đường tới đích dài hơn."),
]


def load_rates(path=RESULTS / "results.json"):
    """Đọc tỉ lệ thắng của cấu hình chính để ghi lên video.

    Input: đường dẫn results.json do main.py tạo.
    Output: dict {map: {tên agent: "trung bình ± độ lệch chuẩn" qua các seed}}.
    """
    runs = json.loads(Path(path).read_text(encoding="utf-8"))["runs"]  # Các lần chạy băng trơn, mỗi seed một dòng
    rates = {}
    for map_name in config.MAPS:
        for algo, name in NAMES.items():
            # Chỉ lấy mức decay chính, vì video dùng agent train ở mức này
            wins = [run["win"] for run in runs
                    if (run["map_name"], run["algo"], run["decay"]) == (map_name, algo, config.EPS_DECAY)]
            # Đổi sang phần trăm và dùng dấu phẩy thập phân như trong báo cáo
            text = f"{np.mean(wins):.2%} ± {np.std(wins):.2%}".replace(".", ",")
            rates.setdefault(map_name, {})[name] = text
    return rates


def play(Q, epsilon, map_name, is_slippery, episodes, hold):
    """Cho agent chơi vài ván và trả lần lượt từng khung hình.

    Input: bảng Q; epsilon (1 = đi ngẫu nhiên, 0 = chỉ dùng Q); map; băng trơn hay không;
        số ván; hold là số khung hình cho mỗi bước.
    Output: generator các tuple (ảnh bản đồ, dòng trạng thái, kết quả ván hoặc "").
    """
    env = make_env(map_name, is_slippery, render_mode="rgb_array")  # Bật chế độ trả ảnh để lấy khung hình
    # Dùng rng và cách đặt seed giống evaluate.evaluate để ra đúng các ván đánh giá đầu tiên
    rng = np.random.default_rng(PLAY_SEED)
    wins = falls = timeouts = 0  # Bộ đếm kết quả qua các ván, hiện dưới bản đồ
    try:
        for episode in range(episodes):  # Chơi lần lượt từng ván
            # Chỉ đặt seed ở ván đầu, đặt lại mỗi ván sẽ lặp cùng một chuỗi trượt
            state, _ = env.reset(seed=PLAY_SEED if episode == 0 else None)
            steps, result = 0, ""  # Ván mới: đếm bước lại từ 0, chưa có kết quả
            while True:  # Mỗi vòng quay một bước, dừng khi đã quay xong kết quả ván
                status = f"Ván {episode + 1}/{episodes}   Bước {steps}   Thắng {wins}   Rơi hố {falls}   Hết giờ {timeouts}"
                # Ván vừa xong thì dừng hình 1 giây để người xem kịp đọc kết quả
                frames = FPS if result else hold
                # Chỉ vẽ bản đồ một lần cho mỗi bước rồi lặp lại khung hình
                board = np.array(env.render())
                if result == "RƠI HỐ":
                    # Gymnasium không vẽ agent khi rơi hố, nên khoanh đỏ cái hố đó cho dễ thấy
                    cell = len(board) // env.unwrapped.nrow
                    row, col = divmod(state, env.unwrapped.ncol)
                    tile = board[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell]
                    edge = cell // 12  # Độ dày viền theo cỡ ô, để 4x4 và 8x8 nhìn như nhau
                    tile[:edge] = tile[-edge:] = tile[:, :edge] = tile[:, -edge:] = (185, 28, 28)
                yield from [(board, status, result)] * frames
                if result:
                    break  # Đã chiếu kết quả xong thì sang ván kế tiếp
                action = epsilon_greedy(Q, state, epsilon, rng)  # Chọn hành động từ Q, hoặc ngẫu nhiên nếu epsilon = 1
                state, reward, terminated, truncated, _ = env.step(action)  # Đi một bước, băng trơn có thể làm lệch hướng
                steps += 1  # Đếm bước để hiện lên màn hình
                # Phân loại kết quả giống evaluate.evaluate, rồi cộng vào bộ đếm
                if terminated and reward > 0:
                    result, wins = "TỚI ĐÍCH", wins + 1
                elif terminated:
                    result, falls = "RƠI HỐ", falls + 1
                elif truncated:
                    result, timeouts = "HẾT GIỜ", timeouts + 1
    finally:
        # Luôn đóng môi trường, kể cả khi video dừng giữa chừng
        env.close()


def _font(size, weight="normal"):
    """Input: cỡ chữ, độ đậm. Output: font DejaVu Sans đi kèm matplotlib (đủ dấu tiếng Việt, máy nào cũng có)."""
    from matplotlib.font_manager import FontProperties, findfont
    from PIL import ImageFont

    return ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans", weight=weight)), size)


def draw_card(title, note):
    """Input: tiêu đề, dòng giải thích. Output: ảnh PIL mở đầu mỗi cảnh."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", SIZE, "#111827")  # Nền tối để phân biệt thẻ mở đầu với cảnh chơi
    draw = ImageDraw.Draw(image)
    # anchor="mm" đặt tâm dòng chữ vào đúng toạ độ
    draw.text((SIZE[0] // 2, 320), title, fill="white", font=_font(44, "bold"), anchor="mm")
    draw.text((SIZE[0] // 2, 400), note, fill="#d1d5db", font=_font(26), anchor="mm")
    return image


def draw_scene(title, panels, rates):
    """Ghép các bản đồ thành một khung hình.

    Input: tiêu đề cảnh; panels là dict {tên agent: (ảnh, trạng thái, kết quả)};
        rates là dict {tên agent: tỉ lệ thắng qua 5 seed}, rỗng nếu cảnh không cần ghi.
    Output: ảnh PIL cỡ SIZE.
    """
    from PIL import Image, ImageDraw

    image = Image.new("RGB", SIZE, "white")  # Nền trắng cho cảnh chơi
    draw = ImageDraw.Draw(image)
    # Tiêu đề cảnh ở giữa, trên cùng
    draw.text((SIZE[0] // 2, 28), title, fill="#111827", font=_font(26, "bold"), anchor="mm")
    for i, (name, (board, status, result)) in enumerate(panels.items()):
        # Chia đều chiều ngang cho các agent, center là giữa phần của agent này
        center = SIZE[0] * (2 * i + 1) // (2 * len(panels))
        left, top = center - BOARD // 2, 92
        # Tên agent nằm ngay trên bản đồ, dùng màu riêng của từng thuật toán
        draw.text((center, 70), name, fill=COLORS[name], font=_font(24, "bold"), anchor="mm")
        if result:
            # Xanh khi tới đích, đỏ khi thua; đặt cạnh tên và viền bản đồ để không che agent
            color = "#15803d" if result == "TỚI ĐÍCH" else "#b91c1c"
            draw.rectangle([left - 6, top - 6, left + BOARD + 5, top + BOARD + 5], fill=color)
            draw.rectangle([left + BOARD - 125, 54, left + BOARD + 5, 86], fill=color)
            draw.text((left + BOARD - 60, 70), result, fill="white", font=_font(18, "bold"), anchor="mm")
        # Phóng bản đồ về cùng cỡ để 4x4 và 8x8 chiếm chỗ như nhau, rồi ghi trạng thái bên dưới
        image.paste(Image.fromarray(board).resize((BOARD, BOARD)), (left, top))
        draw.text((center, top + BOARD + 26), status, fill="#111827", font=_font(20), anchor="mm")
        if name in rates:
            # Vài ván trên video thì hên xui, nên ghi kèm tỉ lệ đo được trên nhiều ván
            draw.text((center, top + BOARD + 60), f"5 seed x 1.000 ván: thắng {rates[name]}",
                      fill=COLORS[name], font=_font(20, "bold"), anchor="mm")
    # Ghi seed ở chân hình để người xem biết hai bên cùng điều kiện và chạy lại được
    draw.text((SIZE[0] // 2, 698), f"Hai bên cùng seed train {TRAIN_SEED}, cùng seed chơi {PLAY_SEED}"
              if len(panels) > 1 else f"Seed chơi {PLAY_SEED}", fill="#6b7280", font=_font(15), anchor="mm")
    return image


def make_video(policies, path, scenes=SCENES):
    """Quay lần lượt các cảnh.

    Input: policies là dict {(map, băng trơn): {tên agent: Q}}; đường dẫn MP4; danh sách cảnh.
        Cảnh đầu tiên luôn là agent chưa học. Output: ghi file MP4.
    """
    import imageio_ffmpeg

    win_rates = load_rates()  # Đọc trước khi mở video, thiếu results.json thì báo lỗi ngay
    # Tạo thư mục results/ nếu chưa có
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(path), SIZE, fps=FPS)  # Mở file MP4, nhận từng khung hình RGB
    writer.send(None)  # Khởi động generator của imageio_ffmpeg trước khi gửi khung hình
    try:
        for number, (map_name, is_slippery, episodes, hold, title, note) in enumerate(scenes):
            # Hiện thẻ mở đầu 3 giây để giáo viên đọc kịp
            card = draw_card(title, note).tobytes()
            for _ in range(3 * FPS):
                writer.send(card)

            # Lấy Q của đúng map và loại băng; epsilon = 0 để chỉ dùng những gì đã học
            agents, epsilon = policies[map_name, is_slippery], 0.0
            if number == 0:
                # Q toàn 0 và epsilon = 1 nghĩa là chưa học gì, mọi bước đều ngẫu nhiên
                agents, epsilon = {"Agent chưa học": np.zeros_like(next(iter(agents.values())))}, 1.0
            # Chỉ cảnh băng trơn của agent đã học mới cần tỉ lệ thắng, băng không trơn luôn thắng
            rates = win_rates[map_name] if is_slippery and number > 0 else {}

            # Mỗi agent một luồng khung hình riêng, chạy song song trên màn hình
            streams = [play(Q, epsilon, map_name, is_slippery, episodes, hold) for Q in agents.values()]
            last, drawn, data = [None] * len(streams), None, None
            for current in zip_longest(*streams):
                # Bên nào chơi xong trước thì giữ nguyên khung hình cuối, chờ bên kia
                last = [new or old for new, old in zip(current, last)]
                # Khung hình lặp lại thì gửi luôn bản đã vẽ cho nhanh
                if drawn is None or any(new is not old for new, old in zip(last, drawn)):
                    drawn, data = last, draw_scene(title, dict(zip(agents, last)), rates).tobytes()
                writer.send(data)  # Ghi một khung hình vào video
            # Dừng ở khung cuối thêm 2 giây để đọc tổng kết của cảnh
            for _ in range(2 * FPS):
                writer.send(data)
    finally:
        # Đóng writer để ffmpeg ghi xong phần cuối file
        writer.close()


def main():
    """Input: siêu tham số trong config.py. Output: results/demo.mp4."""
    # Train mỗi thuật toán một lần cho từng map và từng loại băng
    jobs = [(algo, config.EPS_DECAY, TRAIN_SEED, map_name, is_slippery)
            for map_name in config.MAPS for is_slippery in (False, True) for algo in NAMES]
    policies = {}
    for job, run in zip(jobs, run_many(jobs)):
        # Gom Q theo (map, băng trơn) để mỗi cảnh lấy đúng cặp cần so sánh
        policies.setdefault(job[3:], {})[NAMES[job[0]]] = run["Q"]

    # Lưu vào Lab2/results dù chạy lệnh từ thư mục nào
    path = RESULTS / "demo.mp4"
    print("Đang quay video...")
    make_video(policies, path)
    print(f"Đã lưu {path}")


# Bảo vệ khối chạy chính để multiprocessing hoạt động trên Windows
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Để Windows in được tiếng Việt
    main()
