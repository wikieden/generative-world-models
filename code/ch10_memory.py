"""讲义：第 10 章 长时记忆：转回来还是不是原来那面墙
运行：uv run python ch10_memory.py
"""
import numpy as np


def go_and_return():
    """玩具轨迹（俯视 2D）：朝东走 20 帧 → 原地掉头 → 朝西走回来 → 回到起点再转回朝东。每帧记 (x, y, 朝向)。"""
    poses = [(0.5 * i, 0.0, 0.0) for i in range(20)]
    poses += [(9.5, 0.0, np.pi * k / 4) for k in range(1, 5)]
    poses += [(9.5 - 0.5 * i, 0.0, np.pi) for i in range(1, 20)]
    poses += [(0.0, 0.0, np.pi * (1 - k / 4)) for k in range(1, 4)]   # 转到朝东北，下一帧才完全朝东
    return np.array(poses)


def visible(points, pose, fov=np.deg2rad(90), rng_max=3.0):
    """哪些点落在这台相机的视野（FOV）里：夹角在 ±fov/2 内、距离不超过 rng_max。"""
    x, y, yaw = pose
    d = points - [x, y]
    ang = np.arctan2(d[:, 1], d[:, 0]) - yaw
    ang = (ang + np.pi) % (2 * np.pi) - np.pi
    return (np.abs(ang) <= fov / 2) & (np.hypot(d[:, 0], d[:, 1]) <= rng_max)


def fov_overlap(p, q, n=4000, seed=0):
    """FOV 重叠率（蒙特卡洛）：在场景里撒点，看两台相机都看得见的点占 p 看得见的点的比例。"""
    pts = np.random.default_rng(seed).uniform([-4, -4], [14, 4], size=(n, 2))
    vp, vq = visible(pts, p), visible(pts, q)
    return (vp & vq).sum() / max(vp.sum(), 1)


def worldmem_retrieve(poses, t_now, cur, k=4, w_o=1.0, w_t=0.002, tr=0.9):
    """WorldMem 算法 1：置信度 α = o·w_o − d·w_t（视野重叠高、时间近的优先），贪心挑 k 个，
    每挑一个就把和它太像（重叠 > tr）的候选删掉，避免挑一堆几乎一样的帧。"""
    cand = list(range(t_now))
    alpha = {i: fov_overlap(cur, poses[i]) * w_o - abs(t_now - i) * w_t for i in cand}
    chosen = []
    while cand and len(chosen) < k:
        best = max(cand, key=alpha.get)
        chosen.append(best)
        cand = [j for j in cand if j != best and fov_overlap(poses[best], poses[j]) <= tr]
    return chosen


def sliding_window(t_now, k=4):
    return list(range(t_now - k, t_now))


def main():
    poses = go_and_return()
    t_now = len(poses)
    cur = (0.0, 0.0, 0.0)                       # 回到起点、重新朝东：该想起第 0 帧附近看到的东西
    print("\n第一步 去—回轨迹：一共", t_now, "帧，现在回到起点朝东")

    print("\n第二步 滑动窗口 vs 按视野检索（各取 4 帧）")
    for name, idx in (("滑动窗口（最近 4 帧）", sliding_window(t_now)), ("WorldMem 检索", worldmem_retrieve(poses, t_now, cur))):
        ov = [round(float(fov_overlap(cur, poses[i])), 2) for i in idx]
        print(f"  {name:14s} 帧 {idx}，和现在的视野重叠 {ov}")

    print("\n第三步 检索类记忆省多少（论文自报）")
    print("  VMem：上下文视图少 4 倍、推理快 12 倍；MoC：剪掉 85% 以上的 token 对、注意力 FLOPs 最多省 7 倍")


if __name__ == "__main__":
    main()
