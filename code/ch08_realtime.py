"""讲义：第 8 章 实时系统工程：分块、KV cache、sink
运行：uv run python ch08_realtime.py
"""
from collections import deque

MATRIX_GAME2_SPEEDUP = [  # Matrix-Game 2.0 表 3：一步步加速后的 FPS
    ("+ VAE 缓存", 15.49),
    ("+ 只在前一半 block 放动作模块", 21.03),
    ("+ 去噪 4 步 → 3 步", 25.15),
]


def chunk_timing(chunk, steps=4, fixed_ms=20.0, per_latent_ms=8.0, decode_ms=6.0, pix_per_latent=4):
    """一块 chunk 个潜变量帧（编的耗时模型）：每步去噪 = 固定开销 + 每帧开销；再解码。
    返回 (首帧延迟 ms, 吞吐 FPS)。块越大，固定开销摊得越薄（吞吐高），但要等整块算完才能出第一帧（延迟高）。"""
    t = steps * (fixed_ms + per_latent_ms * chunk) + decode_ms * chunk
    return t, chunk * pix_per_latent / (t / 1000)


def attention_cost(T, L, mode):
    """生成一帧的注意力代价（按 Self Forcing §3.4 的量级）：无 KV cache O(T·L²)，重算重叠帧 O(L² + T·L)，滚动 KV cache O(T·L)。"""
    return {"no_cache": T * L * L, "recompute": L * L + T * L, "rolling": T * L}[mode]


class RollingCache:
    """固定窗口的 KV cache：满了就扔最旧的；sink 个最开头的帧永远不扔（attention sink）。"""

    def __init__(self, window, sink=0):
        self.window, self.sink = window, sink
        self.sinks, self.recent = [], deque()

    def add(self, frame_id):
        if len(self.sinks) < self.sink:
            self.sinks.append(frame_id)
            return
        self.recent.append(frame_id)
        if len(self.sinks) + len(self.recent) > self.window:
            self.recent.popleft()

    def visible(self):
        return self.sinks + list(self.recent)


def main():
    print("\n第一步 分块大小：延迟 vs 吞吐（编的耗时模型）")
    for c in (1, 3, 6):
        lat, fps = chunk_timing(c)
        print(f"  每块 {c} 个潜变量帧：首帧要等 {lat:.0f} ms，吞吐 {fps:.1f} FPS")

    print("\n第二步 KV cache：生成一帧的注意力代价（T = 4 步，窗口 L = 21 帧）")
    for m in ("no_cache", "recompute", "rolling"):
        print(f"  {m:9s} {attention_cost(4, 21, m)}")
    print("  Self Forcing 实测：每次挪窗口都重算 KV → 4.6 FPS；滚动 KV cache → 16.1 FPS")

    print("\n第三步 滚动窗口 + sink：生成到第 12 帧时还看得到哪些帧（窗口 6）")
    for sink in (0, 1):
        c = RollingCache(window=6, sink=sink)
        for i in range(12):
            c.add(i)
        print(f"  sink = {sink}：{c.visible()}")

    print("\n第四步 Matrix-Game 2.0 一步步加速（单 H100）")
    for name, fps in MATRIX_GAME2_SPEEDUP:
        print(f"  {name:22s} {fps:.2f} FPS（每帧 {1000 / fps:.1f} ms）")


if __name__ == "__main__":
    main()
