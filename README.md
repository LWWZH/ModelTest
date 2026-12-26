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
# 1) PC 组包（下载钉版到 models/qwen3cv-int4）
python tools/make_pack.py --precision cpu_int4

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
| `app/.../ui/` | Bench console UI |
| `tools/` | `make_pack.py` 组包、`preflight.py` 桌面金标准、`check_tokenizer.py` 分词校验向量、`push_pack.ps1`/`pull_results.ps1` |
| `models/` | 本地组包产物（不入库） |
| `results/golden/` | 桌面金标准 WAV |
| `results/device/` | 真机拉回的结果（不入库） |

## 测量口径

- 压缩协议：每（包，线程）变体 1 次 warmup（组首条、丢弃）+ 短文本 3 次 / 长文本 2 次测量报中位数，保留全部原始值；插电运行、WakeLock 保活。按真机约 0.5s/帧估算，QUICK 约 19 分钟（原协议约 35 分钟）。
- Headline = 生产形态（INT4、threads=4、与 MicMask 生产一致的 session 选项：`ALL_OPT` +
  intra 线程可调、inter 不设）；全扫描（FP16 + threads {1,2,4,8}）为附录。
- 内存：PSS 前后差、VmHWM/VmRSS（probe 进程）、100ms 原生/Java 堆采样峰值。
- 失败状态逐项记录（`OK/FAIL/CRASH/TIMEOUT/SILENT`），单项超时短文本 900s/长文本 2700s（桌面预飞实测约 3.3s/帧，perftest 式 180s 必然误杀），suite 不因单项失败中止。
- 生成参数用上游默认并逐 run 记录（seed=0）；文本归一化默认跳过，语料为无需归一化的纯文本。

## 已知边界

- 桌面金标准用 numpy PCG64 采样，安卓用 `kotlin.random.Random(seed)`，样本不逐 token 一致，只做人耳对照。
- Ming 适配器、TN 端侧、NNAPI/QNN、流式播放、骁龙数据均为二期范围。
