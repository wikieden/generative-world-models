"""讲义：第 3 章 Genie：离散 token、MaskGIT 和潜在动作
运行：uv run python ch03_genie_lam.py
"""
import numpy as np

GENIE_PARAMS = {"视频 tokenizer": 200e6, "潜在动作模型 LAM": 300e6, "动力学模型（MaskGIT）": 10.1e9}


def total_params(parts):
    return sum(parts.values())


def maskgit_schedule(n_tokens, steps):
    """MaskGIT 余弦掩码表：第 s 步结束时还剩多少 token 被遮住（最后一步为 0）。"""
    left = [int(np.floor(n_tokens * np.cos(np.pi / 2 * (s + 1) / steps))) for s in range(steps)]
    left[-1] = 0
    return left


def make_videos(n=2000, width=16, seed=0):
    """玩具视频：一个小人在 16 格的一维走廊里，每帧左移 / 不动 / 右移 / 跳两格（动作标签不给模型）。"""
    rng = np.random.default_rng(seed)
    moves = np.array([-1, 0, 1, 2])
    pos = rng.integers(2, width - 3, size=n)
    act = rng.integers(0, 4, size=n)
    nxt = np.clip(pos + moves[act], 0, width - 1)
    return pos, nxt, act


def lam_encode(pos, nxt):
    """LAM 编码器的玩具版：看前后两帧，输出一个连续的"变化量"（真模型输出的是向量）。"""
    return (nxt - pos).astype(float)


def kmeans_codebook(x, k=8, iters=20, seed=0):
    """把变化量量化到 k 个码字（VQ 码本），用 k-means 学码本。"""
    rng = np.random.default_rng(seed)
    cb = rng.choice(x, size=k, replace=False) + rng.normal(0, 0.1, k)
    for _ in range(iters):
        idx = np.argmin(np.abs(x[:, None] - cb[None]), 1)
        for j in range(k):
            if (idx == j).any():
                cb[j] = x[idx == j].mean()
    return cb, np.argmin(np.abs(x[:, None] - cb[None]), 1)


def delta_psnr(psnr_true_action, psnr_random_action):
    """Genie 的可控性指标 ΔtPSNR：用推断出的动作生成 vs 用随机动作生成，PSNR 差多少。"""
    return psnr_true_action - psnr_random_action


def iris_seq_len(frames, tokens_per_frame=16):
    """IRIS：每帧 K 个画面 token + 1 个动作 token，L 帧一共 L(K+1) 个 token。"""
    return frames * (tokens_per_frame + 1)


def main():
    print("\n第一步 Genie 三件套")
    for k, v in GENIE_PARAMS.items():
        print(f"  {k}: {v / 1e9:.1f}B")
    print(f"  合计 {total_params(GENIE_PARAMS) / 1e9:.1f}B（论文称 11B）")
    print(f"  MaskGIT 一帧分几步揭开：100 个 token，8 步，每步结束还遮着 {maskgit_schedule(100, 8)}（Genie 实际用 25 步）")

    print("\n第二步 LAM：只看前后两帧，学出 8 个潜在动作")
    pos, nxt, act = make_videos()
    cb, idx = kmeans_codebook(lam_encode(pos, nxt))
    used = sorted({round(float(cb[j]), 2) for j in np.unique(idx)})
    print("  码本里真正被用到的码字（变化量）：", used)
    for a, name in enumerate(["左", "不动", "右", "跳"]):
        print(f"  真动作「{name}」最常被编成码字 {np.bincount(idx[act == a], minlength=8).argmax()}")

    print("\n第三步 可控性：ΔPSNR 越大，动作越管用（编的数）")
    print(f"  用推断动作 25.0 dB，用随机动作 23.2 dB → ΔPSNR = {delta_psnr(25.0, 23.2):.1f} dB")
    print("  IRIS：20 帧 × (16 + 1) =", iris_seq_len(20), "个 token")


if __name__ == "__main__":
    main()
