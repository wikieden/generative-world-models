"""讲义：第 1 章 录像 vs 游戏：交互式世界模型在学什么
运行：uv run python ch01_video_vs_world.py
"""
import numpy as np


def frame_budget_ms(fps):
    """每帧时间预算：1000 / FPS 毫秒。"""
    return 1000.0 / fps


def context_seconds(n_frames, fps):
    """模型能看到的历史有多少秒：上下文帧数 ÷ FPS。"""
    return n_frames / fps


def true_step(x, a):
    """玩具"游戏机"：位置 x 加上动作 a（一维，-1 / 0 / +1）。"""
    return x + a


def model_step(x, a, gain=1.02, bias=0.01):
    """学得不太准的世界模型：每一步都多乘一点、多加一点（编的误差）。"""
    return gain * x + a + bias


def rollout_errors(actions, x0=1.0, teacher_forcing=True):
    """逐步误差。teacher forcing：每步都从真实的上一帧出发；自回归：从模型自己上一步的输出出发。"""
    x_true, x_model, errs = x0, x0, []
    for a in actions:
        prev = x_true if teacher_forcing else x_model
        x_model = model_step(prev, a)
        x_true = true_step(x_true, a)
        errs.append(abs(x_model - x_true))
    return np.array(errs)


def main():
    print("\n第一步 每帧预算和能看到的历史")
    for fps in (24, 20):
        print(f"  {fps} FPS：每帧 {frame_budget_ms(fps):.1f} ms")
    print(f"  GameNGen 64 帧 @ 20 FPS：历史 {context_seconds(64, 20):.1f} 秒")

    print("\n第二步 teacher forcing vs 自回归：同一个模型，误差怎么长")
    actions = np.array([1, 1, 0, -1, 0, 1, 1, 0, 0, -1] * 5)   # 50 步，编的按键序列
    tf = rollout_errors(actions, teacher_forcing=True)
    ar = rollout_errors(actions, teacher_forcing=False)
    for n in (1, 10, 30, 50):
        print(f"  第 {n:2d} 步：teacher forcing 误差 {tf[n - 1]:.3f}，自回归误差 {ar[n - 1]:.3f}")


if __name__ == "__main__":
    main()
