"""讲义：第 9 章 全流程开源框架：minWM 与 Matrix-Game
运行：uv run python ch09_full_stack.py
"""
import numpy as np

MINWM_STAGES = [
    ("0 相机控制微调", "双向多步", "学会跟相机轨迹（PRoPE 注入相机参数）"),
    ("1 AR 扩散训练", "因果多步", "teacher forcing + 因果 mask，能自回归但慢、有 exposure bias"),
    ("2 因果 ODE / 一致性蒸馏初始化", "因果少步", "从 AR 老师的去噪轨迹学一步跳到干净帧"),
    ("3 非对称 DMD", "因果少步", "自 rollout + 双向老师打分，把质量拉回双向水平"),
]


def block_causal_mask(n_frames, chunk):
    """CausVid 式 5：M[i, j] = 1 当且仅当 ⌊j/k⌋ ≤ ⌊i/k⌋ —— 块内互相看，块间只看过去。"""
    i = np.arange(n_frames)[:, None] // chunk
    j = np.arange(n_frames)[None, :] // chunk
    return (j <= i).astype(int)


def error_buffer_inject(history, buffer, gamma, rng):
    """Matrix-Game 3.0 的误差缓冲：从攒下的残差 δ = x̂ − x 里随机抽一个，加到历史帧上 x̃ = x + γδ，
    让模型在训练时就见到"自己画歪了的历史"，学会纠正。"""
    delta = buffer[rng.integers(len(buffer))]
    return history + gamma * delta


def speedup(teacher_steps, student_steps, cfg_teacher=True):
    """少步蒸馏的去噪调用次数之比；老师用 CFG 时每步要跑两次（有条件 + 无条件）。"""
    return teacher_steps * (2 if cfg_teacher else 1) / student_steps


def main():
    print("\n第一步 minWM 四个阶段")
    for name, kind, what in MINWM_STAGES:
        print(f"  {name:22s} [{kind}] {what}")

    print("\n第二步 块因果 mask（6 帧，每块 2 帧）")
    print(block_causal_mask(6, 2))

    print("\n第三步 误差缓冲：训练时故意把历史弄脏")
    rng = np.random.default_rng(0)
    x = np.array([1.0, 0.0, 0.5])
    buffer = [np.array([0.2, -0.1, 0.0]), np.array([-0.3, 0.1, 0.2])]
    print("  干净历史", x, "→ 注入后", error_buffer_inject(x, buffer, 0.5, rng).round(3))

    print("\n第四步 少步蒸馏省多少次去噪调用")
    print(f"  老师 50 步 + CFG → 学生 4 步：{speedup(50, 4):.0f} 倍；学生 3 步：{speedup(50, 3):.1f} 倍")
    print("  Matrix-Game 2.0：1.8B，单 H100 25 FPS；Matrix-Game 3.0：5B，720p 最高 40 FPS")


if __name__ == "__main__":
    main()
