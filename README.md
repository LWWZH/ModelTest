# ModelTest — TTS 端侧可行性测试台 (ttsbench)

为 Taocrypt/MicMask issue #40 做预研：在真机上以真实实现形态（全管线、生产式 ORT 配置）
运行通用 TTS 模型，量测体积 / RTF / 峰值内存 / 首块延迟，产出可直接贴回 issue 的报告。
当前规格（grilling 定版）要点：

- 首发模型：`onnx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice` CPU **INT4** 目录（纯生成）；
  Ming-0.5B 为第二适配器（先桌面验证 host loop 再上机）。
- 判定门槛后置：本工具只出原始数据（品牌/设备档次标注齐全），是否可行与维护者讨论后再定。
- 报告：每 run 一个 zip（`report.json` + 中文 `summary.md` + `log.txt` + `device.txt` + WAV），
  本地保存，`adb pull` 拉回 `results\device\`。

## 快速流程

```powershell
# 1) PC 组包（默认下载钉版 revision 到 models/qwen3cv-int4，SHA 记录在包 manifest；
#    --onnx-revision/--upstream-revision 仅用于刻意升级 pin）
python tools/make_pack.py --precision cpu_int4
#    全扫描附录另需 FP16 包（装到手机后与 INT4 包并存）：
#    python tools/make_pack.py --precision cpu_fp16

# 2) 桌面预飞门（金标准 WAV，进 results/golden/，证明 INT4 图能在 CPU ORT 加载）
python tools/preflight.py --pack models/qwen3cv-int4

# 3) 装应用 + 推包到手机
.\gradlew.bat :app:installDebug
.\tools\push_pack.ps1            # 需先连接真机（adb devices 可见）

# 4) 手机上打开 TTS Bench：刷新 packs -> 运行 Suite（QUICK = INT4/4线程/4语料）
# 5) 拉结果回 PC
.\tools\pull_results.ps1
```

## 目录

| 路径 | 内容 |
|---|---|
| `app/` | Android app（`com.lwwzh.ttsbench`，Kotlin，arm64-only，ORT 1.29.0 CPU EP） |
| `app/.../bench/` | 纯逻辑：语料、套件规划、报告生成、pack manifest 校验、内存采样、SuiteRunner |
| `app/.../tts/` | 适配器接口、BPE 分词器、采样、Qwen3Adapter（inference.py 的 Kotlin 移植） |
| `app/.../probe/` | `:probe` 进程服务与 Messenger 协议（每变体新进程，崩溃隔离） |
| `app/.../ui/` | Bench console UI（pack 状态/导入、suite 与单次运行、结果播放/分享/清理） |
| `tools/` | `make_pack.py` 组包、`preflight.py` 桌面金标准、`check_tokenizer.py` 分词校验向量、`push_pack.ps1`/`pull_results.ps1` |
| `models/` | 本地组包产物（不入库） |
| `results/golden/` | 桌面金标准 WAV（+ `device-smoke-hello.wav` 一条真机冒烟音频，非桌面金标准） |
| `results/device/` | 真机拉回的结果（不入库；`pull_results.ps1` 先拉外部 `files/results`，无结果时经 run-as 拉内部 `files/results`） |
| `results/issue40-qwen3-comment.md` | 贴回 MicMask #40 的历史评论草稿（数字为当时协议下的一组实测，见文内标注） |

## 测量口径

- 压缩协议：每（包，线程）变体 1 次 warmup（组首条、丢弃）+ 短文本 3 次 / 长文本 2 次测量报中位数，保留全部原始值；要求插电运行（未插电时日志告警、逐 run 记录插电状态与电量，<20% 且未插电仍中止剩余项）、WakeLock 保活（不限时，suite 结束释放）。按真机约 0.5s/帧估算，QUICK 约 19 分钟（原协议约 35 分钟）。
- Headline = 生产形态（INT4、threads=4、与 MicMask 生产一致的 session 选项：`ALL_OPT` +
  intra 线程可调、inter 不设）；无 INT4 包时 QUICK 直接报错、头条区显示不可用，绝不以其他精度替代。全扫描（FP16 + threads {1,2,4,8}，FULL 模式扫全部已装包）为附录；未装 FP16 包跑 FULL 时日志告警。
- 内存：PSS 前后差、VmHWM/VmRSS（probe 进程）、100ms 原生/Java 堆采样峰值，汇总中位数（-1 哨兵值不计入）出现在 `summary.md` 的内存明细表、逐项原始值在 `report.json`。VmHWM 是每个 probe 进程的累计峰值，明细表按变体报峰值（非逐语料中位数）。
- 失败状态逐项记录（`OK/FAIL/CRASH/TIMEOUT/SILENT`，加载阶段的崩溃/超时同样记 `CRASH`/`TIMEOUT`），单项超时短文本 900s/长文本 2700s（桌面预飞实测约 3.3s/帧，perftest 式 180s 必然误杀），suite 不因单项失败中止。中位数仅取 OK 运行；一组重复含失败时附录状态列标注 `OK n/m`。
- 安全护栏（协议例外，均记日志与逐项状态）：thermal SEVERE 时项间暂停（最长 5 分钟，仍严重则中止本组剩余项）、未插电 <20% 中止剩余项、失败组在新 probe 进程中重启（上限 2 次，重启前补一次 warmup）。用户点「停止」则剩余项不合成记录。
- 生成参数用上游默认并逐 run 记录（seed=0，冻结值与包内 `inference.py`/`generation_config.json` 的 parity 由 `make_pack.py`/`preflight.py` 门校验）；文本归一化默认跳过，语料为无需归一化的纯文本。
- 附加逐项指标（`report.json`）：CPU%、thermal 前后值、RMS/peak/clipped（SILENT 判定用）、加载耗时、帧数与分阶段耗时；日志另有 perftest 风格 `RESULT|…` 行。
- 单次运行（自由文本）是探索模式：无 warmup/重复/中位数、不出 zip 报告、不作为测量数据；pack 经 `push_pack.ps1`（内部 `files/packs`）或应用内 SAF 导入，suite 前统一做 manifest 校验。

## 已知边界

- 桌面金标准用 numpy PCG64 采样，安卓用 `kotlin.random.Random(seed)`，样本不逐 token 一致，只做人耳对照。
- Ming 适配器、TN 端侧、NNAPI/QNN、流式播放、骁龙数据均为二期范围。
