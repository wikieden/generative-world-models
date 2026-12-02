"""讲义：第 2 章 Tokenizer：把视频压成潜变量
运行：uv run python ch02_tokenizer.py
"""
import numpy as np

COSMOS_DAVIS_PSNR = {  # Cosmos 表 5 / 表 6（0.1 版，DAVIS 数据集），越高越好
    "4×8×8": {"连续 CV": 32.80, "离散 DV": 28.81},
    "8×8×8": {"连续 CV": 30.61, "离散 DV": 27.51},
    "8×16×16": {"连续 CV": 27.60, "离散 DV": 25.09},
}


def compression_ratio(st, sh, sw, c_latent, c_in=3):
    """压缩比：一个潜变量位置覆盖 st×sh×sw 个像素 × 3 个颜色通道，换成 c_latent 个数。"""
    return st * sh * sw * c_in / c_latent


def latent_grid(frames, h, w, st=4, sh=8, sw=8):
    """因果 3D VAE 的潜变量网格：第一帧单独编码，其余每 st 帧压成 1 帧（1 + T/st）。"""
    return 1 + (frames - 1) // st, h // sh, w // sw


def dit_tokens(grid, patch=2):
    """DiT 再做 patch×patch 的 patchify 之后的 token 数。"""
    t, h, w = grid
    return t * (h // patch) * (w // patch)


def fsq_vocab(levels):
    """FSQ 的词表大小：每一维有几档，各维相乘。"""
    return int(np.prod(levels))


def fsq_quantize(z, levels):
    """FSQ：每一维先用 tanh 压到 (-1, 1)，再四舍五入到 L 档之一（返回每维的档位编号）。"""
    out = []
    for v, L in zip(z, levels):
        half = (L - 1) / 2
        out.append(int(np.round(np.tanh(v) * half + half)))
    return out


def vq_quantize(z, codebook):
    """VQ：在码本里找最近的那个向量，返回它的编号。"""
    return int(np.argmin(((codebook - z) ** 2).sum(1)))


def min_action_delay_ms(st, fps):
    """时间压缩 st 倍：每接一次动作至少要出一个潜变量帧 = st 个像素帧。"""
    return st * 1000.0 / fps


def main():
    print("\n第一步 压缩比")
    print(f"  Cosmos CV 4×8×8，16 通道：{compression_ratio(4, 8, 8, 16):.0f} 倍")
    print(f"  LTX-Video 8×32×32，128 通道：{compression_ratio(8, 32, 32, 128):.0f} 倍")
    g = latent_grid(81, 480, 832)
    print(f"  81 帧 480×832 → 潜变量网格 {g}，共 {np.prod(g):,} 个位置；2×2 patchify 后 {dit_tokens(g):,} 个 token")

    print("\n第二步 离散：VQ 查最近，FSQ 逐维取整")
    codebook = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    print("  VQ：z = (0.8, 0.3) 最近的码字编号 =", vq_quantize(np.array([0.8, 0.3]), codebook))
    print("  FSQ levels (8,8,8,5,5,5) 词表 =", fsq_vocab((8, 8, 8, 5, 5, 5)))
    print("  FSQ：z = (0.3, -2.0, 0.0) 在 levels (8, 8, 5) 下的档位 =", fsq_quantize([0.3, -2.0, 0.0], (8, 8, 5)))

    print("\n第三步 连续 vs 离散的重建质量（Cosmos，DAVIS PSNR）")
    for k, v in COSMOS_DAVIS_PSNR.items():
        print(f"  {k:>8}：连续 {v['连续 CV']:.2f} dB，离散 {v['离散 DV']:.2f} dB，差 {v['连续 CV'] - v['离散 DV']:.2f} dB")

    print("\n第四步 时间压缩给动作响应设下限")
    for st in (1, 4, 8):
        print(f"  时间压缩 {st}×，24 FPS：每次动作至少隔 {min_action_delay_ms(st, 24):.1f} ms 才看得到变化")


if __name__ == "__main__":
    main()
