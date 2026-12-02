# 生成式世界模型

**在线阅读：<https://wikieden.github.io/generative-world-models/>** · [讲义目录](https://wikieden.github.io/generative-world-models/lessons/index.html) · [全部动画](https://wikieden.github.io/generative-world-models/animations/index.html) · [复习卡片](https://wikieden.github.io/generative-world-models/review.html) · [全部讲义书](https://wikieden.github.io/ai-books/)

> 12 章 · 12 个动画（GIF + 可交互页面）· 26 张静态图 · 24 张复习卡片 · 覆盖 GameNGen、Genie、DIAMOND、Cosmos / LTX-Video tokenizer、Diffusion Forcing、CausVid、Self Forcing、LingBot-World、Matrix-Game 2.0 / 3.0、minWM、WorldMem、Physics-IQ、WorldMemBench、Dreamer 4 等 31 篇论文

## 这本书讲什么

从"交互式世界模型到底在学什么函数"讲起：一个能被按键操控的视频生成器，必须因果、必须在 40 毫秒内出一帧。然后沿着 2024–2026 年的路线，一个零件一个零件地拆：视频怎么压缩、离散路线为什么慢、连续扩散怎么接动作、每帧独立加噪怎么统一各种生成方式、少步蒸馏和 Self Forcing 怎么把 100 秒压到 0.7 秒、KV cache 和 sink 怎么做实时。最后三章讲还没解决的问题：长时记忆、评测失真，以及 2026 年"像素模型只当渲染器"的路线分叉。

- **适合谁**：会扩散模型的基础（DDPM、DDIM、CFG、DiT、少步生成），缺的部分在 [《从零读懂扩散模型》](https://wikieden.github.io/diffusion-from-scratch/lessons/index.html) 补；世界模型的流派划分见 [《世界模型与 WAM 流派》](https://wikieden.github.io/world-models-wam/lessons/index.html)；
- **读完能做什么**：读懂 2025–2026 年交互式世界模型论文的方法一节和速度表（首帧延迟、吞吐、步数、分块各指什么），说清楚一个开源项目（minWM、Matrix-Game）从文生视频底座到实时世界模型的每一步，看到新系统的数字知道先问什么；
- **怎么读**：按章顺序读。每章先看讲解和动画，再自己做练习，最后用复习卡片隔几天考自己。

## 讲解的特点

- **一次一小步**：每个概念按"白话类比 → 公式（每个符号说清楚怎么读）→ 小数字亲手算一遍 → 一句话"讲。
- **关键机制都有图和动画**：误差怎么滚雪球、9 帧怎么压成 3 帧、LAM 码字怎么被自动发现、一步去噪为什么糊、调度矩阵怎么走、三种动作注入、分块和 KV 窗口、块因果 mask、去—回轨迹上的记忆检索、冻结模型骗过指标，都配了静态图（`notes/figures/`）和可以拖动的交互动画。
- **对照原文**：讲到论文的地方标本地文本行号（如 GameNGen L159–L160），只来自调研报告、没打开原文的数字明确标出。
- **保留真实的学习过程**：练习与作答记录里是学习时的原话、对错和点评。
- **术语不设门槛**：缩写第一次出现就给英文全称并逐词解释，全书缩写见 [缩写与术语表](https://wikieden.github.io/generative-world-models/lessons/appendix-glossary.html)。
- **每章都有代码对照**：`solutions/chapter-code/` 每章一个 NumPy 模块 + notebook，配测试核对和讲义一致；只算讲过的例子，不提前给练习答案。
- **每章收尾有口诀**：全部口诀汇总在本页末尾。

## 示例动画

<table>
<tr>
<td width="33%" valign="top"><img src="https://wikieden.github.io/generative-world-models/animations/01-video-vs-world.gif" width="100%" alt="第 1 章 · 录像 vs 游戏"><br><b>第 1 章 · 录像 vs 游戏</b><br>同样 8 帧：一次画完 vs 逐帧听按键<br><a href="https://wikieden.github.io/generative-world-models/lessons/01-video-vs-world.html">讲义</a> · <a href="https://wikieden.github.io/generative-world-models/animations/01-video-vs-world.html">▶ 交互</a></td>
<td width="33%" valign="top"><img src="https://wikieden.github.io/generative-world-models/animations/05-diffusion-forcing.gif" width="100%" alt="第 5 章 · Diffusion Forcing"><br><b>第 5 章 · Diffusion Forcing</b><br>调度矩阵：全序列、自回归、金字塔<br><a href="https://wikieden.github.io/generative-world-models/lessons/05-diffusion-forcing.html">讲义</a> · <a href="https://wikieden.github.io/generative-world-models/animations/05-diffusion-forcing.html">▶ 交互</a></td>
<td width="33%" valign="top"><img src="https://wikieden.github.io/generative-world-models/animations/07-self-forcing.gif" width="100%" alt="第 7 章 · Self Forcing"><br><b>第 7 章 · Self Forcing</b><br>训练时用真帧还是自己画的帧<br><a href="https://wikieden.github.io/generative-world-models/lessons/07-self-forcing.html">讲义</a> · <a href="https://wikieden.github.io/generative-world-models/animations/07-self-forcing.html">▶ 交互</a></td>
</tr>
<tr>
<td width="33%" valign="top"><img src="https://wikieden.github.io/generative-world-models/animations/08-realtime.gif" width="100%" alt="第 8 章 · 实时系统工程"><br><b>第 8 章 · 实时系统工程</b><br>分块大小：吞吐和首帧延迟的拉锯<br><a href="https://wikieden.github.io/generative-world-models/lessons/08-realtime.html">讲义</a> · <a href="https://wikieden.github.io/generative-world-models/animations/08-realtime.html">▶ 交互</a></td>
<td width="33%" valign="top"><img src="https://wikieden.github.io/generative-world-models/animations/10-memory.gif" width="100%" alt="第 10 章 · 长时记忆"><br><b>第 10 章 · 长时记忆</b><br>去—回轨迹：滑动窗口 vs 检索<br><a href="https://wikieden.github.io/generative-world-models/lessons/10-memory.html">讲义</a> · <a href="https://wikieden.github.io/generative-world-models/animations/10-memory.html">▶ 交互</a></td>
<td width="33%" valign="top"><img src="https://wikieden.github.io/generative-world-models/animations/11-evaluation.gif" width="100%" alt="第 11 章 · 评测"><br><b>第 11 章 · 评测</b><br>冻结画面骗过回访一致性<br><a href="https://wikieden.github.io/generative-world-models/lessons/11-evaluation.html">讲义</a> · <a href="https://wikieden.github.io/generative-world-models/animations/11-evaluation.html">▶ 交互</a></td>
</tr>
</table>

全部动画见 [动画目录](https://wikieden.github.io/generative-world-models/animations/index.html)。

## 目录

| 章 | 主题 | 一句话精要 | 动画 | 卡片 | 状态 |
|---|---|---|---|---|---|
| [01](https://wikieden.github.io/generative-world-models/lessons/01-video-vs-world.html) | 录像 vs 游戏：交互式世界模型在学什么 | $q(o_n \mid o_{<n}, a_{\le n})$：看着旧画面和刚按的键画下一帧；训练喂真帧、玩时喂自己的帧，误差滚雪球 | [▶](https://wikieden.github.io/generative-world-models/animations/01-video-vs-world.html) | G01–G03 | ✅ 讲解完，练习待作答 |
| [02](https://wikieden.github.io/generative-world-models/lessons/02-tokenizer.html) | Tokenizer：把视频压成潜变量 | 压缩比 = 时×高×宽×3÷通道；连续比离散重建好 2.5–4 dB；时间 4× 让按键至少等 4 帧 | [▶](https://wikieden.github.io/generative-world-models/animations/02-tokenizer.html) | G04–G05 | ✅ 讲解完，练习待作答 |
| [03](https://wikieden.github.io/generative-world-models/lessons/03-genie-lam.html) | Genie：离散 token、MaskGIT 和潜在动作 | LAM 码本只有 8 格，无标签视频里学出按键；MaskGIT 每帧 25 步，约 1 FPS | [▶](https://wikieden.github.io/generative-world-models/animations/03-genie-lam.html) | G06–G07 | ✅ 讲解完，练习待作答 |
| [04](https://wikieden.github.io/generative-world-models/lessons/04-diffusion-wm.html) | DIAMOND 与 GameNGen：连续扩散当世界模型 | 一步去噪 = 后验均值会糊；GameNGen 4 步 50 ms、20 FPS；历史加噪防漂移 | [▶](https://wikieden.github.io/generative-world-models/animations/04-diffusion-wm.html) | G08–G09 | ✅ 讲解完，练习待作答 |
| [05](https://wikieden.github.io/generative-world-models/lessons/05-diffusion-forcing.html) | Diffusion Forcing：每一帧自己的噪声等级 | 每帧独立噪声等级，全序列 / 逐帧 / 金字塔都是特例；调度矩阵换生成方式不重训 | [▶](https://wikieden.github.io/generative-world-models/animations/05-diffusion-forcing.html) | G10–G11 | ✅ 讲解完，练习待作答 |
| [06](https://wikieden.github.io/generative-world-models/lessons/06-action-injection.html) | 动作怎么送进模型：adaLN、cross-attention、Plücker | adaLN 全局调制、cross-attn 各自提问、Plücker 逐像素光线；冻结主干只训 adapter | [▶](https://wikieden.github.io/generative-world-models/animations/06-action-injection.html) | G12–G13 | ✅ 讲解完，练习待作答 |
| [07](https://wikieden.github.io/generative-world-models/lessons/07-self-forcing.html) | 蒸馏到少步因果：DMD → CausVid → Self Forcing | DMD 用两个打分之差推学生；Self Forcing 训练时就用自己的帧，同速质量回升 | [▶](https://wikieden.github.io/generative-world-models/animations/07-self-forcing.html) | G14–G15 | ✅ 讲解完，练习待作答 |
| [08](https://wikieden.github.io/generative-world-models/lessons/08-realtime.html) | 实时系统工程：分块、KV cache、sink | 吞吐和首帧延迟两本账；滚动 KV cache 平方变线性；首帧钉成 sink | [▶](https://wikieden.github.io/generative-world-models/animations/08-realtime.html) | G16–G17 | ✅ 讲解完，练习待作答 |
| [09](https://wikieden.github.io/generative-world-models/lessons/09-full-stack.html) | 全流程开源框架：minWM 与 Matrix-Game | minWM 四阶段：相机控制 → 因果化 → 少步初始化 → 非对称 DMD；Matrix-Game 误差缓冲 | [▶](https://wikieden.github.io/generative-world-models/animations/09-full-stack.html) | G18–G19 | ✅ 讲解完，练习待作答 |
| [10](https://wikieden.github.io/generative-world-models/lessons/10-memory.html) | 长时记忆：转回来还是不是原来那面墙 | 漂移 vs 遗忘；WorldMem 按视野重叠减时差挑记忆帧；五条记忆路线 | [▶](https://wikieden.github.io/generative-world-models/animations/10-memory.html) | G20–G21 | ✅ 讲解完，练习待作答 |
| [11](https://wikieden.github.io/generative-world-models/lessons/11-evaluation.html) | 评测：指标会被作弊，物理和画质是两回事 | 冻结画面骗过回访一致性；Physics-IQ 最好 29.5%；多次回访越来越差 | [▶](https://wikieden.github.io/generative-world-models/animations/11-evaluation.html) | G22–G23 | ✅ 讲解完，练习待作答 |
| [12](https://wikieden.github.io/generative-world-models/lessons/12-frontier.html) | 前沿与路线之争：渲染器、状态机和 agent | Dreamer 4 在想象里挖钻石；像素模型当渲染器不当状态机；像素 vs 表征 | [▶](https://wikieden.github.io/generative-world-models/animations/12-frontier.html) | G24 | ✅ 讲解完，练习待作答 |
| [附录](https://wikieden.github.io/generative-world-models/lessons/appendix-glossary.html) | 缩写与术语表 | 85 个缩写、22 个术语 | — | — | 随讲随补 |

## 联系与合作

欢迎来信：<wikieden@gmail.com>。可以合作的方向：

- 讲义勘误与建议
- 课程 / 企业内训
- 内容合作与转载授权
- 赞助本系列持续更新

赞助请发邮件联系。

---

本仓库由私有学习仓库里的脚本 `tools/publish-transformer/build.py` 自动生成，内容摘自讲义目录，不要直接修改这里的文件。
