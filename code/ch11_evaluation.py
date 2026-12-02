"""讲义：第 11 章 评测：指标会被作弊，物理和画质是两回事
运行：uv run python ch11_evaluation.py
"""
import numpy as np

PHYSICS_IQ_BEST = 29.5   # Physics-IQ：最好的模型（VideoPoet multiframe）只拿到 29.5 分（满分 100 = 真实视频的物理随机性）


def world_strip(n=400, seed=0):
    """一条一维"全景"：相机在上面左右平移，每帧看到其中 32 个像素。"""
    rng = np.random.default_rng(seed)
    return np.convolve(rng.uniform(0, 1, n), np.ones(5) / 5, mode="same")


def go_and_return_shifts(steps=20, speed=3):
    """相机指令：先往右走 steps 帧，再往左走回来（"去—回"轨迹）。"""
    return [speed] * steps + [-speed] * steps


def render(strip, pos, w=32):
    return strip[pos:pos + w].copy()


def run_model(strip, shifts, kind, start=100, seed=1):
    """三个"模型"：truth = 真实画面；good = 跟着相机走、每帧有一点生成误差；frozen = 崩了之后一直重复第一帧。"""
    rng = np.random.default_rng(seed)
    pos, frames = start, [render(strip, start)]
    for s in shifts:
        pos += s
        f = render(strip, pos)
        if kind == "good":
            f = f + rng.normal(0, 0.02, f.shape)
        if kind == "frozen":
            f = frames[0].copy()
        frames.append(f)
    return np.array(frames)


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 99.0 if mse < 1e-10 else 10 * np.log10(1.0 / mse)


def revisit_psnr(frames):
    """回访一致性：回到起点那一帧 vs 第一帧。"""
    return psnr(frames[-1], frames[0])


def motion(frames):
    """运动量：相邻帧平均差多少。冻结的视频是 0。"""
    return float(np.mean(np.abs(np.diff(frames, axis=0))))


def camera_follow_error(frames, shifts, max_shift=6):
    """相机跟随误差：从相邻两帧反推平移量（找最对得上的位移），和指令比。"""
    errs = []
    for f0, f1, s in zip(frames[:-1], frames[1:], shifts):
        cands = range(-max_shift, max_shift + 1)
        est = min(cands, key=lambda k: np.mean((f0[max(k, 0):32 + min(k, 0)] - f1[max(-k, 0):32 - max(k, 0)]) ** 2))
        errs.append(abs(est - s))
    return float(np.mean(errs))


def main():
    strip, shifts = world_strip(), go_and_return_shifts()
    print("\n第一步 去—回轨迹上三个模型的分数")
    print(f"  {'模型':8s} {'回访 PSNR':>9s} {'运动量':>7s} {'相机跟随误差':>10s}")
    for kind in ("truth", "good", "frozen"):
        f = run_model(strip, shifts, kind)
        print(f"  {kind:8s} {revisit_psnr(f):9.1f} {motion(f):7.3f} {camera_follow_error(f, shifts):10.2f}")
    print("  只看回访 PSNR：冻结的模型和真值并列 99，比认真画的 good 还高；加上运动量和相机跟随误差就露馅了")

    print("\n第二步 物理和画质是两回事")
    print(f"  Physics-IQ 最好的模型 {PHYSICS_IQ_BEST}% / 满分 100%")


if __name__ == "__main__":
    main()
