"""讲义：第 12 章 前沿与路线之争：渲染器、状态机和 agent
运行：uv run python ch12_frontier.py
"""

CONTEXT = {  # 模型实际看得到的历史：(帧数, FPS)
    "GameNGen（DOOM）": (64, 20),
    "Dreamer 4（Minecraft）": (192, 20),
}

ROUTES = [
    ("纯神经引擎", "像素模型自己当状态机 + 渲染器", "Genie 3、Matrix-Game 2.0 / 3.0"),
    ("引擎管逻辑", "传统引擎算玩法和物理，模型只重渲染", "Matrix-Game 4.0"),
    ("规划器 + 渲染器", "大语言模型拆目标、检查进度，像素模型画", "Genie 4"),
    ("显式 3D", "点云 / 高斯泼溅当持久状态", "Voyager、Marble"),
    ("表征空间预测", "不画像素，在特征空间预测未来做规划", "V-JEPA 2"),
]


def context_seconds(frames, fps):
    return frames / fps


def label_fraction(labeled_hours, total_hours):
    """有动作标签的视频占多少。"""
    return labeled_hours / total_hours


def ms_per_frame(fps):
    return 1000.0 / fps


def main():
    print("\n第一步 Dreamer 4：在想象里练出钻石")
    for k, (n, fps) in CONTEXT.items():
        print(f"  {k}：{n} 帧 @ {fps} FPS = {context_seconds(n, fps):.1f} 秒上下文")
    print(f"  动作标签：100 / 2500 小时 = {label_fraction(100, 2500):.0%}，动作生成准确率仍达到全标签的 80% 以上")

    print("\n第二步 帧率换成每帧毫秒")
    for name, fps in (("Genie 3（720p）", 24), ("Matrix-Game 4.0（RTX 5080）", 67), ("Matrix-Game 3.0（5B，720p）", 40)):
        print(f"  {name}：{fps} FPS = 每帧 {ms_per_frame(fps):.1f} ms")

    print("\n第三步 五条路线")
    for name, how, who in ROUTES:
        print(f"  {name:8s} {how}（{who}）")


if __name__ == "__main__":
    main()
