"""讲义：第 4 章 DIAMOND 与 GameNGen：连续扩散当世界模型
运行：uv run python ch04_diffusion_wm.py
"""
import numpy as np

GAMENGEN_STEPS_PSNR = {"1 步蒸馏": 31.10, 1: 25.47, 2: 31.91, 4: 32.58, 8: 32.55, 16: 32.44, 32: 32.32, 64: 32.19}  # 表 1
GAMENGEN_CONTEXT_PSNR = {64: 22.36, 32: 22.31, 16: 22.28, 8: 22.26, 4: 22.26, 2: 22.03, 1: 20.94}  # 表 2


def gamengen_latency_ms(steps, step_ms=10.0, decoder_ms=10.0):
    """GameNGen 每帧耗时：去噪 steps 次（每次 10 ms）+ 解码一次（10 ms），单 TPU-v5。"""
    return steps * step_ms + decoder_ms


def noise_bucket(alpha, max_level=0.7, n_buckets=10):
    """GameNGen 噪声增强：上下文帧加的噪声 α ∈ [0, 0.7]，切成 10 档，每档一个可学的嵌入。"""
    return min(int(alpha / max_level * n_buckets), n_buckets - 1)


def one_step_guess(outcomes, probs):
    """一步去噪的最优解（L2 损失）= 所有可能结果的平均：结果有两种时，就画在两者中间 → 糊。"""
    return float(np.dot(outcomes, probs))


def multi_step_sample(outcomes, probs, seed=0):
    """多步采样会被推向其中一个模式：这里直接按概率挑一个（示意）。"""
    return float(np.random.default_rng(seed).choice(outcomes, p=probs))


def main():
    print("\n第一步 DIAMOND：动作进 adaptive group norm，历史帧按通道拼接（见讲义）")
    print("  对手往左或往右各一半：一步去噪画在", one_step_guess([-1.0, 1.0], [0.5, 0.5]), "（两者中间，糊）")
    print("  多步采样画在", multi_step_sample([-1.0, 1.0], [0.5, 0.5]), "（落到一个模式上，清楚）")

    print("\n第二步 GameNGen 的时间账")
    for s in (1, 4, 20):
        ms = gamengen_latency_ms(s)
        print(f"  {s:2d} 步：每帧 {ms:.0f} ms → {1000 / ms:.1f} FPS")
    print("  步数 vs PSNR：", GAMENGEN_STEPS_PSNR)

    print("\n第三步 噪声增强：α 落在哪一档")
    for a in (0.0, 0.05, 0.35, 0.69):
        print(f"  α = {a:.2f} → 第 {noise_bucket(a)} 档")

    print("\n第四步 上下文帧数 vs PSNR（teacher forcing 评估）")
    for n, p in GAMENGEN_CONTEXT_PSNR.items():
        print(f"  {n:2d} 帧：{p:.2f} dB")


if __name__ == "__main__":
    main()
