"""讲义：第 7 章 蒸馏到少步因果：DMD → CausVid → Self Forcing
运行：uv run python ch07_self_forcing.py
"""
import numpy as np

SPEED = {  # Self Forcing 表 1（单 H100，832×480）：(吞吐 FPS, 首帧延迟 s, VBench 总分)
    "Wan2.1 双向 1.3B": (0.78, 103, 84.26),
    "CausVid（同底座）": (17.0, 0.69, 81.20),
    "Self Forcing 分块": (17.0, 0.69, 84.31),
    "Self Forcing 逐帧": (8.9, 0.45, 84.26),
}


def dmd_toy(mu=0.0, s=2.0, data_mu=2.0, data_s=0.5, lr=0.05, steps=200, n=4096, seed=0):
    """一维 DMD：生成器 x = μ + s·z。梯度 = −E[(s_real − s_fake)·∂x/∂θ]，s_real 是数据分布的打分，
    s_fake 是"生成器当前分布"的打分（真 DMD 里是一个在线训练的扩散模型，这里直接用解析式）。"""
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        z = rng.normal(size=n)
        x = mu + s * z
        s_real = -(x - data_mu) / data_s ** 2
        s_fake = -(x - mu) / s ** 2
        diff = s_real - s_fake
        mu -= lr * -(diff * 1.0).mean()      # ∂x/∂μ = 1
        s -= lr * -(diff * z).mean()         # ∂x/∂s = z
        s = max(s, 1e-3)
    return mu, s


def backprop_steps(n_frames, n_denoise, truncated=True):
    """训练时要反传多少次去噪调用：全反传 = 帧数 × 步数；梯度截断 = 每帧只反传最后一步。"""
    return n_frames if truncated else n_frames * n_denoise


def random_exit_steps(n_frames, n_denoise, seed=0):
    """Self Forcing：每个序列随机挑一个去噪步 s ∈ [1, T] 当"最后一步"，所有中间步都轮得到监督。"""
    rng = np.random.default_rng(seed)
    return rng.integers(1, n_denoise + 1, size=n_frames)


def main():
    print("\n第一步 DMD：两个打分之差推着生成器走")
    for steps in (0, 3, 10, 200):
        mu, s = dmd_toy(steps=steps)
        print(f"  训练 {steps:3d} 步：生成器 μ = {mu:.3f}，s = {s:.3f}（数据 μ = 2，s = 0.5）")

    print("\n第二步 CausVid / Self Forcing 的速度（Self Forcing 表 1）")
    for k, (fps, lat, vb) in SPEED.items():
        print(f"  {k:16s} 吞吐 {fps:5.2f} FPS，首帧延迟 {lat:6.2f} s，VBench {vb}")
    print(f"  首帧延迟：双向 103 s → 分块 0.69 s，快 {103 / 0.69:.0f} 倍")

    print("\n第三步 梯度截断：21 个潜变量帧 × 4 步去噪")
    print("  全反传：", backprop_steps(21, 4, truncated=False), "次；截断后：", backprop_steps(21, 4), "次")
    print("  一批 8 个序列各自随机挑的退出步：", random_exit_steps(8, 4))

    print("\n第四步 Self Forcing++：训练只见过 5 秒，生成拉到 4 分 15 秒")
    print(f"  255 s / 5 s = {255 / 5:.0f} 倍")


if __name__ == "__main__":
    main()
