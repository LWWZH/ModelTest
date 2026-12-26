按之前回复在真机上做了第一组实测数据。自建了一个 benchmark app，全管线在端侧推理（分词→prompt 组装→AR 解码→声码器，无预计算输入），先放 Qwen3-TTS-12Hz-0.6B-CustomVoice 的结果。后续计划可能调整，也会继续补其他模型的数据，包括小参数量的模型。

**测试条件**

- 设备：OnePlus PLC110，天玑 9400+（MT6991，8 核，RAM 15389 MiB），Android 17 / SDK 37，arm64-v8a
- 模型：onnx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice，CPU INT4 目录（revision `18b0bf898d21`，Apache-2.0）
  - 图文件合计 1291.6 MB；整包（含 tokenizer/config）1307.6 MB；模型加载约 2.9 s
- 运行时：ONNX Runtime 1.29.0，CPU EP，intra-op threads=4，ALL_OPT（镜像 MicMask 生产 TTS 的 session 配置）
- 协议：每语料 1 次 warmup（丢弃）+ 3 次测量取中位数；固定 seed 与默认采样参数；纯生成模式（内置说话人：中文 Vivian / 英文 Ryan）

**结果（中位数）**

| 语料 | 总合成时间 | RTF | 首个可播音频块 | 音频时长 | 帧数 | 峰值 VmHWM |
|---|---|---|---|---|---|---|
| 中文短句（23 字） | 44.0 s | 7.34 | 14.6 s | 6.00 s | 75 | 1670 MiB |
| 中文长文（159 字） | 299.6 s | 8.25 | 16.9 s | 36.32 s | 454 | 1840 MiB |
| English short | 51.6 s | 9.08 | 18.2 s | 5.68 s | 71 | 1841 MiB |
| English long | 272.1 s | 9.24 | 19.0 s | 29.44 s | 368 | 1841 MiB |

**分阶段耗时**（以中文长文为例）：前端分词 39 ms、prefill 0.92 s、AR decode 274.9 s（约 0.61 s/帧，占总时长约 92%）、声码器 23.8 s。其余语料 decode 占比相同量级。CPU 占用约 406%（4 线程基本打满）。

**内存**：进程峰值 VmHWM 1.84 GiB（长文本），原生堆采样峰值最高 2.46 GB。测量期间全程无热节流（thermal status 恒 0），电量 93%→85%。

**几点观察**

- INT4 包体 1.29 GB，和 GPT-SoVITS 现包（约 615 MB）不在一个量级，端侧分发要接受这个体积。
- 速度主要瓶颈在逐帧 AR decode（含每帧 15 次 code predictor 调用），不是声码器也不是前端。
- 同一套 INT4 图在桌面 12 核 CPU 上实测 RTF 约 40，手机 XNNPACK 反而快约 4–5 倍，桌面数字不能外推端侧。
- 以上仅为天玑 9400+ 旗舰机数据，不代表中端机。是否可行、门槛怎么定，等这组数据后我们再讨论；后续还会补 FP16 对照、线程扫描，以及更小参数量模型（0.5B 档）的同口径数据。

完整报告（JSON + 每条 WAV + 日志）有本地存档，需要的话可以发上来。
