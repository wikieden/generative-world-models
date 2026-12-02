"""讲义：第 5 章 Diffusion Forcing：每一帧自己的噪声等级
运行：uv run python ch05_diffusion_forcing.py
"""
import numpy as np


def noise_levels(scheme, T=6, K=10, rng=None):
    """训练时每帧的噪声等级 k_t（0 = 干净，K = 纯噪声）。四种做法只差在这一行。"""
    rng = rng or np.random.default_rng(0)
    if scheme == "full_sequence":        # 全序列扩散：所有帧同一个噪声等级
        return np.full(T, rng.integers(0, K + 1))
    if scheme == "teacher_forcing":      # 下一帧预测：过去全干净，只有最后一帧加噪
        return np.r_[np.zeros(T - 1, int), rng.integers(1, K + 1)]
    if scheme == "diffusion_forcing":    # 每帧独立随机
        return rng.integers(0, K + 1, size=T)
    if scheme == "pyramid":              # 越往后越吵（Rolling Diffusion / MAGI-1 那样单调递增）
        return np.linspace(0, K, T).round().astype(int)
    raise ValueError(scheme)


def sampling_matrix(T=4, K=4, lag=1):
    """DF 采样的调度矩阵 K[m, t]：每一行是一轮，每帧比前一帧落后 lag 档（金字塔形）。"""
    rows = []
    for m in range(K + (T - 1) * lag + 1):
        rows.append([int(np.clip(K - m + t * lag, 0, K)) for t in range(T)])
    return np.array(rows)


def circle_data(n=3000, seed=0):
    """玩具视频：一个点在单位圆上匀速转（每帧 0.3 弧度）。数据都在圆上 = "合理的画面"。"""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    x = np.c_[np.cos(th), np.sin(th)]
    y = np.c_[np.cos(th + 0.3), np.sin(th + 0.3)]
    return x, y


def features(x):
    r2 = (x ** 2).sum(1, keepdims=True)
    return np.hstack([x, x * r2])


def fit(context_noise, seed=0):
    """用最小二乘学一个"下一帧预测器"。context_noise = 0 是 teacher forcing；> 0 是给上下文加噪（DF 的思路）。"""
    rng = np.random.default_rng(seed)
    x, y = circle_data()
    sig = rng.uniform(0, context_noise, (len(x), 1))
    xn = x + sig * rng.normal(size=x.shape)
    F = features(xn)
    return np.linalg.solve(F.T @ F + 1e-3 * np.eye(4), F.T @ y)   # 加一点点岭回归，避免干净数据下特征共线


def rollout_radius_error(W, steps=200, gen_noise=0.02, seed=1):
    """自回归 rollout：每步生成都带一点误差（gen_noise），看半径离 1 多远（离开"合理画面"有多远）。"""
    rng = np.random.default_rng(seed)
    x = np.array([[1.0, 0.0]])
    errs = []
    for _ in range(steps):
        x = features(x) @ W + gen_noise * rng.normal(size=(1, 2))
        x = np.clip(x, -10, 10)                  # 发散了就封顶，免得溢出
        errs.append(abs(np.linalg.norm(x) - 1))
    return np.array(errs)


def main():
    print("\n第一步 四种训练配置：每帧噪声等级（T = 6，K = 10）")
    for s in ("full_sequence", "teacher_forcing", "diffusion_forcing", "pyramid"):
        print(f"  {s:18s} {noise_levels(s)}")

    print("\n第二步 采样调度矩阵（T = 4 帧，K = 4 档，每帧落后 1 档）")
    print(sampling_matrix())

    print("\n第三步 只在干净上下文上训 vs 上下文加噪训：自回归 200 步")
    for name, cn in (("teacher forcing（上下文干净）", 0.0), ("上下文加噪（DF 式）", 0.3)):
        e = rollout_radius_error(fit(cn))
        print(f"  {name}：第 1 / 4 / 6 步偏离 {e[0]:.3f} / {e[3]:.3f} / {e[5]:.3f}，第 200 步偏离 {e[199]:.3f}")


if __name__ == "__main__":
    main()
