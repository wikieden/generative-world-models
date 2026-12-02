"""讲义：第 6 章 动作怎么送进模型：adaLN、cross-attention、Plücker
运行：uv run python ch06_action_injection.py
"""
import numpy as np

KEYS = ["W", "A", "S", "D", "Space", "Shift"]


def multi_hot(pressed):
    """键盘动作编码成 multi-hot：按下的键为 1，可以同时按几个。"""
    return np.array([1.0 if k in pressed else 0.0 for k in KEYS])


def layer_norm(h, eps=1e-5):
    return (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + eps)


def adaln(h, a, W_scale, W_shift):
    """adaLN：动作向量 a 算出每个通道的缩放和平移，调制归一化后的特征（整帧所有 token 共用一组）。"""
    return layer_norm(h) * (1 + a @ W_scale) + a @ W_shift


def cross_attention(h, act_tokens, Wq, Wk, Wv):
    """cross-attention：画面 token 当 query，去"问"动作 token（key / value）；每个 token 可以取不同的东西。"""
    q, k, v = h @ Wq, act_tokens @ Wk, act_tokens @ Wv
    s = q @ k.T / np.sqrt(q.shape[-1])
    w = np.exp(s - s.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    return h + w @ v, w


def plucker(K, R, t, h=4, w=4):
    """Plücker 嵌入：每个像素一条光线，记 (方向 d, 力矩 o × d)，共 6 维 → (h, w, 6)。R, t 是相机到世界的旋转和位置。"""
    Kinv = np.linalg.inv(K)
    out = np.zeros((h, w, 6))
    for i in range(h):
        for j in range(w):
            d = R @ Kinv @ np.array([j + 0.5, i + 0.5, 1.0])
            d /= np.linalg.norm(d)
            out[i, j] = np.r_[d, np.cross(t, d)]
    return out


def adapter_params(d_model, d_action, n_blocks):
    """只训 adaLN adapter 时要学的参数：每个 block 一个 d_action → 2·d_model 的投影（缩放 + 平移）。"""
    return n_blocks * d_action * 2 * d_model


def main():
    rng = np.random.default_rng(0)
    print("\n第一步 动作长什么样")
    print("  按住 W + Shift 的 multi-hot：", multi_hot({"W", "Shift"}))

    print("\n第二步 adaLN：一个动作调制整帧")
    h = rng.normal(size=(3, 4))                    # 3 个画面 token，每个 4 维
    a = multi_hot({"W"})
    Ws, Wb = 0.1 * rng.normal(size=(6, 4)), 0.1 * rng.normal(size=(6, 4))
    print("  调制后第 1 个 token：", adaln(h, a, Ws, Wb)[0].round(3))

    print("\n第三步 cross-attention：每个 token 自己挑动作 token")
    acts = np.eye(2, 4) * 3                        # 两个动作 token（比如"键盘"和"鼠标"）
    r2 = np.random.default_rng(2)                  # 投影矩阵单独一个种子
    _, w = cross_attention(h, acts, *(r2.normal(size=(4, 4)) for _ in range(3)))
    print("  注意力权重（行 = 画面 token，列 = 动作 token）：\n", w.round(2))

    print("\n第四步 Plücker：相机绕竖直轴转 10°，光线方向一起变")
    K = np.array([[2.0, 0, 2], [0, 2.0, 2], [0, 0, 1]])
    th = np.deg2rad(10)
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    p0, p1 = plucker(K, np.eye(3), np.zeros(3)), plucker(K, Ry, np.zeros(3))
    print("  形状", p0.shape, "；左上像素方向：转前", p0[0, 0, :3].round(3), "转后", p1[0, 0, :3].round(3))
    p2 = plucker(K, np.eye(3), np.array([1.0, 0, 0]))
    print("  相机右移 1 米：方向不变", p2[0, 0, :3].round(3), "，力矩变了", p2[0, 0, 3:].round(3))

    print("\n第五步 冻结主干、只训 adapter：要学多少参数（示意尺寸）")
    n = adapter_params(1536, 64, 30)
    print(f"  d = 1536、动作嵌入 64 维、30 个 block：{n / 1e6:.1f}M，约占 13 亿参数主干的 {n / 1.3e9:.2%}")


if __name__ == "__main__":
    main()
