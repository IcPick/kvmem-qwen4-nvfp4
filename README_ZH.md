<h1 align="center">KVMem for Qwen4 NVFP4 GGUF + DFlash2 + 内置 MTP + 视觉</h1>

<p align="center">
  <a href="./README.md"><kbd>&nbsp; EN &nbsp;</kbd></a>
  &nbsp;|&nbsp;
  <a href="./README_ZH.md"><kbd><b>&nbsp; 中文 &nbsp;</b></kbd></a>
</p>

<p align="center">
  <b>Windows x64（<code>sm_120a</code> / CUDA 13.2）免编译开箱即用</b> &middot;
  <b><code>KVMem v0.20.poly1</code> 升级对接 <code>llama.cpp b13024</code></b> &middot;
  <b>单张 32 GB RTX 5090 运行 256K–1M 上下文 + NVFP4 + DFlash2 / 内置 MTP + 视觉</b> &middot;
  <b>新增：临时/保护两级 + 逻辑时钟 GDSF KV 驻留调度</b>
</p>

<p align="center">
  <b>配套无损 NVFP4 GGUF 模型包（Hugging Face）：</b>
  <a href="https://huggingface.co/IcPick/Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4-GGUF/blob/main/README_ZH.md"><code>IcPick/Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4-GGUF</code></a><br/>
  <b>Windows RTX 5090 预编译发布包：</b>
  <a href="https://github.com/IcPick/kvmem-qwen4-nvfp4/releases"><code>kvmem-qwen4-win-x64-cu132-sm120a.zip</code></a>
</p>

> **最新升级 — 临时/保护两级 + 逻辑时钟 GDSF KV 驻留调度（详见 [第 3 节](#3-多会话-kv-驻留调度临时保护两级--逻辑时钟-gdsf)）：**
> 替换上游 `--kvmem-sessions` 主机内存目录的KVCache纯时间 LRU 淘汰，长主会话KVCache无需客户端打标签、也无需显存固定分区。一次性无头后台请求（标题生成、记忆抽取、摘要翻译，即使共用相同 System Prompt）全部留在**临时临时组**（`reuse == 0`），既不拨动衰减时钟也不顶掉**保护组**的 256K–1M 主会话KV；当你真正开启新多轮主会话聊满约 10 轮时，旧弃坑会话KVCache平滑老化让位，而一旦旧主会话续上一句则瞬间满血回到第一顺位。

---

## 1. 开箱即用指南（Windows 预编译版）

1. 从 [Releases](https://github.com/IcPick/kvmem-qwen4-nvfp4/releases) 下载 **`kvmem-qwen4-win-x64-cu132-sm120a.zip`**，解压至存放 [Hugging Face](https://huggingface.co/IcPick/Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4-GGUF/blob/main/README_ZH.md) `.gguf` 权重文件的同一目录。
2. **运行环境要求**：
   - NVIDIA Blackwell 架构显卡（`sm_120a`：RTX 5090 / RTX 5080 / RTX PRO 6000 Blackwell）及新版 NVIDIA 驱动
   - **CUDA 13.2 Runtime**（`cublas64_13.dll`、`cublasLt64_13.dll` 位于 `PATH` 或与 `llama-kvmem-server.exe` 同目录）
   - Visual C++ 2022/2026 x64 运行库
3. 双击 `launch-scripts/` 下对应场景的启动脚本（所有 `v2` 脚本均指向通用单文件 `Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4.gguf`，磁盘 39.67 GiB / 42.6 GB → GPU 显存 ~21.0–23.2 GiB 且 256K–1M KV 卸载至主机内存，无需 `--ple` 参数；同时仍兼容 `--ple`/`--shard` 拆包用法）：
   - `run_kvmem_v2_256k_dflash2_vision.bat` — **主力推荐**：256K KVMem + DFlash2-Q8 + 视觉（净显存 ~22.5–23.2 GiB，数学/文本 **250–269 tok/s**，视觉 OCR 2.82s）。
   - `run_kvmem_v2_256k_mtp_vision.bat` — **高频识图/OCR 专用**：256K KVMem + 内置 MTP + 视觉（净显存 ~24.3 GiB，**视觉 OCR 148 tok/s @ 48.2% 草稿接收率**，零额外草稿文件）。
   - `run_kvmem_v2_1m_dflash2.bat` — **完整 1M 纯文本上下文**：1,048,576 上下文 + DFlash2-Q8（净显存 ~21.9 GiB，**244.6 tok/s**）。
   - `run_kvmem_v2_1m_dflash2_vision.bat` — **完整 1M 上下文 + DFlash2-Q8 + 视觉**：1,048,576 上下文 + DFlash2-Q8 + 视觉（峰值净显存 ~23.2 GiB，数学 **249.8 tok/s** / OCR 2.81s）。
   - `run_kvmem_v2_1m_mtp_vision.bat` — **完整 1M 上下文 + 内置 MTP + 视觉**：1,048,576 上下文 + 内置 MTP（`--spec-kv-dtype q8_0`）+ 视觉（峰值净显存 ~26–27 GiB，32 GB RTX 5090 实测通过）。
   - `run_llamacpp_v2_dflash2.bat` — 原版 `llama.cpp >= b13004` 非 KVMem 极速模式（最高 **296.7 tok/s**）。

*(若主机内存 ≤ 32 GB，去掉脚本中的 `-lzm off -ot per_layer_token_embd=CPU`，即可走默认 `-lzm auto` 从 NVMe 懒加载 19.07 GiB FP8 PLE，速度差仅 ~1%。)*

### Qwen4 官方采样参数与全自动思考（`auto`）

魔改版 `llama-kvmem-server.exe` 默认开启 **`--reasoning auto`**（自动从 Qwen4 模板探测思考默认开，按每条请求的 `reasoning_effort` 在 `xhigh`/`high`/`low`/`off`/`none` 间无冲突自动联动，且无需命令行写死 `--temp`，自动在官方两套采样参数间按请求切换）：

| 模式 | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repeat_penalty` | 思考切换方式 |
|---|---:|---:|---:|---:|---:|---:|---|
| **思考模式（默认）** | `1.0` | `0.95` | `20` | `0.05` *(脚本默认)* / `0.0` *(原版)* | `0.0` | `1.0` | 默认自动（`--reasoning auto`；或 `--enable-thinking`） |
| **非思考模式（直答）** | `0.7` | `0.80` | `20` | `0.05` *(脚本默认)* / `0.0` *(原版)* | `1.5` | `1.0` | 按请求传 `reasoning_effort="off"/"none"`、`enable_thinking=false` 或 `--no-think` |

*(注：全部 `launch-scripts/*.bat` 已预设 `MIN_P=0.05`［`--min-p 0.05`］，用于在保持写作多样性的同时截断中文生成时极低概率的偶发英文尾词；需严格对齐原版 `0.0` 时修改脚本里的 `MIN_P=0.0` 即可。LM Studio Windows 用户建议在 **Settings → Runtime** 中选用 **`CUDA 13 llama.cpp (Windows)` >= `2.86.0`** 内核。原版 `run_llamacpp_v2_dflash2.bat` 保留显式思考采样参数，因原版 `llama-server.exe` 默认值为 `temp=0.80, top_k=40`。)*

---

## 2. 架构与魔改原理

上游 [**KVMem v0.20.poly1**](https://github.com/kvmem/kvmem) 仅通过 **PolyStrata** 后端支持 Qwen4（不支持 NVFP4 `.scale` 且显式禁用了外挂 `--spec-type draft-dflash`），而其 `llama.cpp` 后端版本早于 `b13024`（缺少 `qwen4exp`、伴生 `.scale` NVFP4、拆包 `--ple` 与 DFlash2）。

本仓库将 KVMem 的 `llama.cpp` 后端升级至 **`b13024`**，并将所有缺失环节整合为单一原生二进制：

### A. 新增 `llama_memory_kvmem_hybrid_idx` 适配层（`src/adapter/llama-memory-kvmem-hybrid-idx.{h,cpp}`）
- `qwen4exp.cpp`（第 470 与 627 行）写死了 `static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)`，直接将 `LLM_ARCH_QWEN4EXP` 路由给旧版 `llama_memory_kvmem_hybrid` 会触发未定义行为并崩溃。
- `llama_memory_kvmem_hybrid_idx` 继承自 `llama_memory_hybrid_idx` 并将 **`filter_idx` 置为 `nullptr`**（`mctx_idx == nullptr`），令 `qwen4exp.cpp` 原生回落至 KVMem 选定显存工作集上的稠密 `build_attn(...)`，干净触发 `kvmem_capture_q/k/v` 钩子且无 `kpool` 槽位重映射冲突。
- 全部 **30 层 GDN 循环层与 PLE `conv1d` 状态（`get_p_l(il)`）** 完整保留于 `llama_memory_recurrent`，配合 `b13024` 原生 `cparams.rs_replay` 实现状态回滚。
- 在 `backends/llamacpp/src/models/qwen4exp.cpp` 的全部 10 层全注意力层接入 Q/K/V 捕获钩子（`kvmem_capture_q/k/v`）。

### B. Qwen4 内存与投机采样 CLI 扩展（`tools/llama-kvmem-server.cpp`）
- 新增 **`--ple, --shard PATH,...`**（通过 `common_model_load` / `llama_model_load_from_splits` 加载拆包 FP8 PLE）。
- 新增 **`-ot, --override-tensor PATTERN=BUFT,...`**（例如 `-ot per_layer_token_embd=CPU` 将 19.07 GiB PLE 常驻主机内存）。
- 新增 **`-lzm, --lazy-mode on|off|auto`**（显式控制 NVMe 懒加载 PLE 或常驻内存）。
- 选择 `--spec-type draft-dflash` 时自动跳过旧版 Qwen3.5 `ReplaySSM` 的 `n_max<=5` 启动限制（解锁 Qwen4 `block_size=8` 的 `n_max=7`）。

### C. 为何 Qwen4 + KVMem 的 PCIe 内存卸载几乎不掉速（内存预算拆解）

Qwen4-35B-A3B 的结构与主机内存 KV 卸载高度契合：
- **稀疏 35B-A3B 活跃计算量**：40 层主干 × 256 个路由专家，单 token 仅激活 **8 个路由专家 + 1 个共享专家（约 3B 活跃参数）**——每步解码仅触碰约 3.1% 的 MoE 权重。
- **仅 1/4 的层产生 KV Cache**：40 层中有 30 层为 **Gated DeltaNet（GDN）** 线性循环层，只占恒定 **62.8 MiB** O(1) 显存状态（`recurrent_bytes = 62,914,560`，`conv_bytes = 2,949,120`）；仅 **10 层（1/4）** 为全注意力 QSA 层（`2 KV heads × 256 head_dim`）：
  - **单 Token KV 体积**：`q8_0` 精确为 **10.625 KiB/token**（`f16` 为 **20.0 KiB/token**）。
  - **主机内存全量 KV 占用（`q8_0`）**：**256K 仅 2.66 GiB**、**512K 仅 5.31 GiB**、**1M 仅 10.63 GiB**（显存端固定 `--kvmem-budget 16384` 活跃窗口仅占 ~170–181 MiB）。
- **每轮极小 PCIe 搬运量**：从主机内存召回高分 KV 页进 16K 显存窗口（例如 83K 大海捞针实测 `stage_in = 240` 块 × 32 token = 7,680 token），单轮 PCIe 传输仅 **~79.7 MiB**（PCIe 4.0/5.0 x16 `< 3 ms`）。配合显存常驻 GDN 状态，在 **203K token**（16K 显存窗的 12.4 倍）下解码仍达 **171–209 tok/s**，预填充达 **5,941 tok/s**。
- **20.5B FP8 PLE 卸载（`per_layer_token_embd`，19.07 GiB `F8_E4M3`）**：单 token O(1) 行查找表；移出显存至内存（`-lzm off -ot per_layer_token_embd=CPU`）或 NVMe 懒加载（`-lzm auto`）可净省 19.07 GiB 显存，两者吞吐差仅 **~1%**（`295.5` vs `292.4 tok/s`）。

#### 端到端显存与主机内存预算（RTX 5090 32 GB，通用单文件 `NVFP4` 39.67 GiB / 42.6 GB，`q8_0` KV）

| 上下文与投机模式 | GPU 净显存 | 主机内存 — PLE 锁内存（`-lzm off -ot`） | 主机内存 — NVMe 懒加载（`-lzm auto`） | 推荐系统内存 |
|---|---:|---:|---:|---|
| 256K KVMem + DFlash2-Q8 + 视觉 | ~23.2 GiB | ~22–25 GiB *(19.1G PLE + ~2.7G KV)* | ~5–8 GiB *(PLE 经 SSD mmap)* | 32 GB（`-lzm auto`）/ 48–64 GB（锁内存） |
| 256K KVMem + 内置 MTP + 视觉 | ~24.3 GiB | ~22–25 GiB | ~5–8 GiB | 32 GB（`-lzm auto`）/ 48–64 GB（锁内存） |
| 512K KVMem + DFlash2-Q8（203K 实测） | ~22.1 GiB | ~25–28 GiB *(19.1G PLE + ~5.3G KV)* | ~8–11 GiB | 32 GB（`-lzm auto`）/ 48–64 GB（锁内存） |
| 1M KVMem + DFlash2-Q8（+ 视觉） | ~21.9–23.2 GiB | ~31–35 GiB *(19.1G PLE + ~10.6G KV)* | ~13–17 GiB | 32 GB（`-lzm auto`）/ 64 GB（锁内存 + 多会话） |
| 1M KVMem + 内置 MTP + 视觉 | ~26–27 GiB（`--spec-kv-dtype q8_0`） | ~31–35 GiB | ~13–17 GiB | 32 GB（`-lzm auto`）/ 64 GB（锁内存） |

*(注：KVMem 默认 `--kvmem-host-mib 16384`［4 路会话共享 16 GiB 主机 KV 上限］。若需同时驻留多个 1M 会话请适当调大 `--kvmem-host-mib`。)*

---

## 3. 多会话 KV 驻留调度：临时/保护两级 + 逻辑时钟 GDSF

### 为何原版纯 LRU 会在个人 / Agent 场景反复顶掉主会话

在 KVMem 架构下，完整的 256K–1M 历史 KV 按 32-token 分页常驻主机内存（`--kvmem-host-mib`），显存里仅维护当前通道的热工作集（`--kvmem-budget`，Qwen4 `q8_0` 下 `16K` 仅 `~170 MiB`、`128K` 仅 `~1.33 GiB`）。单通道串行（`-np 1`）切换会话时，`detach_conv()` 会通过 `raw_->has_k_gpu / has_v_gpu` 直接跳过已镜像进内存的旧块（近乎零拷贝切出），切回时 `attach_conv()` 仅单程 H2D 拉回热工作集（PCIe 4.0/5.0 下 `16K` 约 **3–8 ms**、`128K` 约 **30–65 ms**），显存本身不需要切死任何固定辅区。

真正的痛点在 **Host RAM 保留目录淘汰层**（`--kvmem-sessions`，默认 `4`）：上游 `plan_content_group_publication()` 与 `select_content_eviction()` 仅按**纯时间 LRU** 处决旧组，无视上下文长度与多轮复用价值。后台连续进来 4 个一次性无头请求（摘要、记忆抽取、翻译、标题生成），就会直接占满全部保留组，把 500K–1M 主会话从主机内存连根抹杀，下一轮被迫全量重算。

### 调度与淘汰架构拓扑

```mermaid
flowchart TD
    REQ["新到达请求 (主会话 / 工具续写 / 后台无头请求)"] --> GPU["单通道 GPU 热工作集 (-np 1，不划固定分区)<br/>16K (~170 MiB) 或 128K (~1.33 GiB) 活跃页"]
    GPU -->|"detach_conv: 已入内存旧块直接跳过 (n_skip)"| PARK["主机内存分页池 (--kvmem-host-mib)<br/>完整 256K-1M 历史 (32-token 块)"]
    PARK -->|"attach_conv: 单程 H2D 恢复热工作集 (~3-65 ms)"| GPU

    GPU --> GATE{"observe_reuse(): 是否实测真续写?<br/>(action == extend 且 lcp >= input_end)"}

    GATE -->|"否: 首轮新请求 / 仅共用 System Prompt"| PROB["临时组 Probation (reuse_count == 0)<br/>记录 active_tick = protected_clock<br/>不拨动 protected_clock"]
    GATE -->|"是: 多轮续写 / 历史主会话回归"| PROT["保护组 Protected (reuse_count = source + 1)<br/>推进 ++protected_clock<br/>重置 active_tick = protected_clock (衰减归 1.0)"]

    PROB --> DIR["Host RAM 会话保留目录 (--kvmem-sessions N)"]
    PROT --> DIR

    DIR --> FULL{"保留组名额或内存上限已满?"}
    FULL -->|"未满"| KEEP["多会话在主机内存中共存"]
    FULL -->|"已满"| EVICT["四级淘汰优先级<br/>1. 优先回收同组冗余旧快照<br/>2. 优先淘汰临时组 (reuse == 0) 中 GDSF 最低分<br/>3. 再淘汰保护组 (reuse > 0) 中衰减后 GDSF 最低分<br/>4. 同分回落最老 last_used (LRU)"]
```

### 保护分公式与典型场景行为

长主会话KVCache的保留不依赖客户端打标签、不做死板的单槽硬锁、也不使用睡一觉就会清零的墙上时钟 TTL；所有保留目录与字节压力淘汰统一收敛至 [`kvmem/include/kvmem/content_cache.hpp`](kvmem/include/kvmem/content_cache.hpp) 与 [`tools/kvmem-lane-conversations.h`](tools/kvmem-lane-conversations.h) 的按需计分公式：

$$\text{Score} = \log_2\!\left(1 + \frac{\text{tokens}}{1024}\right) \times \big(1 + \ln(1 + \text{reuse})\big) \times 0.85^{(\text{protected\_clock} - \text{active\_tick})}$$

- **对数长度代价（`log2`）**：既让长主会话远甩开几百 token 的一次性短请求，又避免弃坑的 1M 老会话对活跃的 20K 新主会话形成 50 倍死垄断（压至 ~2 倍温和优势）。
- **真续写准入门槛（`op.is_continuation`）**：多个一次性无头请求即使共用同一段 System Prompt（`lcp < input_end`），仍可命中前缀加速预填充，但**不会被误判为多轮主会话**，始终留在临时组且不推进衰减时钟。
- **有效轮次逻辑时钟（`0.85^age`）**：只在真正发生其他保护会话续写时才递增时钟，挂机或睡觉期间原地冻龄不掉分。

| 典型使用场景 | 调度器响应 | 实际效果 |
|---|---|---|
| **夜间挂机 8 小时 + 后台刷 50 个一次性无头请求** | 无头请求全留在临时组（`reuse == 0`），`protected_clock` 纹丝不动（$0.85^0 = 1.0$） | 1M 主会话原地冻龄、稳居第一 |
| **临时切出去问 3 轮短支线（`4K`，`reuse=3`）** | 老主会话仅衰减 $0.85^3 = 0.61$，分数仍高出支线 6 倍以上 | 主会话零受损，容量告急时先退支线 |
| **真弃坑 1M 老会话，开新 20K 主会话猛聊 10 轮** | 对数代价压缩 + $0.85^{10} \approx 0.20$ 指数衰减令老会话跌破新会话 | 满额时旧会话体面退位，新主会话平滑接班 |
| **老主会话在被淘汰前又续上 1 句** | `active_tick = ++protected_clock`，衰减因子瞬间归 `1.0` | 老主会话一秒满血重回榜一，新会话退居二线 |

**在线观测（`/slots`）：** 每条通道的 `kvmem.conversations` JSON 新增 `"eviction_policy": "probation_gdsf"`、`"protected_clock"`、`"protected_groups"` 与 `"probation_groups"` 四个实时字段。已通过 `content_cache_test`、`kvmem-lane-conversations-test` 与 `conversation-store-test` 全量验证（旧接口零元数据调用保持原版 LRU 兼容）。

---

## 4. 完整工程排障报告：实测捕获并修复的 8 项底层 Bug

以下 8 个问题均在 RTX 5090 端到端压测中定位并修复：

| # | 组件与文件 | 根因 | 未修复后果 | 修复方式 |
|---|---|---|---|---|
| 1 | **`llama.cpp b13024` 转换器**<br>`conversion/base.py:1506` | `_include_ple_tensor` 仅匹配 `per_layer_token_embd.weight`，遗漏 `.scale`（`0.00512695`）。 | `--ple-only` 导出的 FP8 PLE 静默丢弃 `.scale`，输出被放大 **195 倍**。 | `_include_ple_tensor` 同时匹配 `.weight` 与 `.scale`（`patches/llamacpp-b13024-converter-fixes.patch`）。 |
| 2 | **`llama.cpp b13024` 转换器**<br>`conversion/qwen.py:930`, `qwen4exp.py:64` | `DFlashModel.set_vocab` 非绑定调用 `Qwen4ExpTextModel.set_vocab(self)`，导致无参 `super()` 崩溃并跳过 `get_vocab_base_pre`（`"qwen4"`）。 | 无法将 `RadixArk/Qwen4-35B-A3B-Dflash2` 转为正确的 `qwen4` 预分词 GGUF。 | 改为显式 `TextModel.set_vocab(self)` 并转发 `target_cls.get_vocab_base_pre`（`patches/llamacpp-b13024-converter-fixes.patch`）。 |
| 3 | **KVMem + `b13024` DFlash2**<br>`common/speculative.cpp:1256` | `b13024` 新增的 GPU 直传 `use_dev_features` 路径（`add_embd_row`）未拷贝 `logical_pos` 到 `batch_inject.tokens[idx]`。 | 从纯文本切换至视觉 M-RoPE 回合时 `ctx_dft` 残留脏行（`X=99 > Y=93`，HTTP 500）。 | 补齐 `batch_inject.tokens[idx].logical_pos = batch_in.tokens[row].logical_pos`。 |
| 4 | **KVMem + `b13024` 视觉**<br>`tools/server/server-common.cpp:1590` | `oaicompat_chat_process_media` 调用了 `get_media_marker(false)`（每次随机），而 `kvmem-vision.cpp` 初始化 `mtmd` 使用 `get_media_marker(true)`。 | 所有视觉请求均返回 HTTP 400（`media markers (0) != bitmaps (1)`）。 | 将 `oaicompat_chat_process_media` 统一对齐为 `get_media_marker(true)`。 |
| 5 | **KVMem + `qwen4exp` 内置 MTP**<br>`src/adapter/llama-memory-kvmem.cpp:5643` | `llama_kvmem_remove_logical(ctx_dft, ...)` 将独立的原生 `qwen4exp` MTP 上下文（`llama_memory_hybrid_idx`）误路由至目标模型 KVMem，而非裁切 `ctx_dft`。 | 内置 MTP 在校验阶段崩溃（`X=93 > Y=91`，HTTP 500）。 | 判断 `ctx` 是否实际持有 KVMem 内存；独立原生 `llama_memory_hybrid_idx` MTP 上下文改为裁切自身 KV + `mem_idx` + 循环状态。 |
| 6 | **KVMem + `b13024` PEG 聊天解析器**<br>`tools/llama-kvmem-server.cpp` | `b13024` 的 `qwen3-coder.cpp` 改用 token 级 PEG 匹配 `<think>`、`</think>`、`<tool_call>`（`p.token(...)` 校验 `ctx.tokens[pos]`），而 KVMem 传入的是空 token ID 的纯字符串 `common_chat_input`。 | 流式与非流式前端均无法识别思考块（`reasoning_content`）与工具调用（`tool_calls`），原始 XML 标签直接漏进 `content`。 | 使用 `common_chat_input_tokenize(vocab, ...)` 编码 `pp.generation_prompt`，并在 `StreamChatOut`、`ResponsesStreamOut` 与 `parse_assistant_output` 中全链路喂入 `(piece, token_id)`。 |
| 7 | **KVMem 思考与 `reasoning_effort` 全自动模式**<br>`tools/kvmem-chat-template.h`、`tools/llama-kvmem-server.cpp` | 服务端默认 `enable_thinking=false` 并强行注入 Jinja，且未根据客户端 `reasoning_effort` 自动翻转或识别 `"off"`。 | 前端壳传 `reasoning_effort=xhigh/high/low`（或开思考时传 `"off"`）会触发 Qwen4 模板冲突报错（`Conflicting thinking settings`）。 | 增加 `--reasoning auto` 默认自动探测模板思考能力，自动对齐 `reasoning_effort` 与 `enable_thinking`（`xhigh/high/low`→`true`、`off/none`→`false`），同时恢复按请求自动切换官方双档采样。 |
| 8 | **KVMem 多轮工具续写压力驱逐盲区**<br>`src/adapter/llama-memory-kvmem.cpp`、`tools/llama-kvmem-driver.cpp`、`src/adapter/llama-kvmem-hooks.h` | 在 Agent 多轮提示词超 `16K` 显存预算且命中上一轮生成后终点（`state_.output > 0`）时，本轮新 prefill 进来的 `role="tool"` 块会被 `pressure_scores()` 打 `0.0` 分，一旦滑出 `recent_tokens=1024` 即在生成前被老提示词踢出显存，且 `turn_tool_continuation` 冻结了检索（`retrieve=false`）。 | 单次工具返回超 `1,024` tokens 时前半段静默丢失，原版 Stock 与 Direct 均出现严重失明、乱编 ID/URL 与思考死循环。 | 新增 `turn_spans_.pressure_keep` 在 prefill/decode 压力驱逐时保护当前活跃用户问题与本轮新到达的驻留块（上限为 3/4 预算且避让媒体块）。已在默认 `--kvmem-budget 16384` 下实测通过 30K–192K 多轮工具续写（单次工具返回 12.2K–165K tok）与 65K 大海捞针全绿验收。 |

---

## 5. 深度实测对比：DFlash2 与内置 MTP（含视觉场景）

为何社区常称 DFlash *“不支持视觉，需改用 MTP”*？在 `llama-kvmem-server.exe` 中用完全相同的提示词与高密度信息图（2,114 token 识图回合）进行了同台实测：

| 模式（KVMem 256K + V2 NVFP4 + `ple-FP8` + 视觉） | 净显存 | 数学 / 代码 `tg` | 技术文本（512 tok）`tg` | **视觉 OCR `tg` 与耗时** | **视觉 OCR 草稿接收率** |
|---|---:|---:|---:|---:|---:|
| **DFlash2-Q8（`n_max=7`，额外 411 MiB）** | **+23.2 GiB** | **269.2 tok/s** *(37.3%)* | 164.4 tok/s *(14.6%)* | 127.9 tok/s（3.01s） | **13.6%**（`124/910`） |
| **内置 MTP（`n_max=3`，0 额外下载）** | +24.3 GiB | 193.3 tok/s *(54.1%)* | **170.9 tok/s** *(42.2%)* | **148.1 tok/s（2.81s）** | **48.2%**（`151/313`） |

**原理解析：**
1. **DFlash2 + 视觉在修复 Bug #3（`logical_pos`）与 Bug #4（`media_marker`）后可零报错稳定运行**。但 DFlash2 属于纯文本草稿模型，其滑动窗草稿缓存会跳过固定 M-RoPE 图像补丁行（`common/speculative.cpp:1242`），仅摄入文本 token 的目标隐藏特征；因此在纯读图 OCR 回合接收率会降至 **13.6%**（~128 tok/s），而一旦转入后续文本/代码/数学对话即刻恢复 **269 tok/s**，并少占 **1.1 GiB 显存**。
2. **内置 MTP + 视觉**直接基于目标模型末层隐藏状态（已注意力融合全部 2,076 个视觉 token）进行预测，因此在密集识图回合仍维持 **48.2% 高接收率**（**148.1 tok/s**，视觉回合比 DFlash2 快 +16%），且无需额外下载草稿权重。

---

## 6. RTX 5090（32 GB，Blackwell `sm_120a`）完整实验报告

测试环境：单卡 NVIDIA GeForce RTX 5090（32,607 MiB 显存），CUDA 13.2，VS2026 BuildTools v18.7.2，`BLACKWELL_NATIVE_FP4 = 1`，`NATIVE_FP8 = 1`，FlashAttention 开启，KV `q8_0/q8_0`。

### A. 魔改 KVMem（`llama-kvmem-server.exe`，`--kvmem-budget 16384`）
| 编号 | 测试配置 | 逻辑 `-c` | 提示词长度 | 峰值净显存 | 预填充 `pp` | 生成 `tg` | 实测客观证据 |
|---|---|---:|---:|---:|---:|---:|---|
| `K1` | V2 + `ple-FP8` + 视觉（83K 三针，5.1× 显存窗） | 262,144 | 83,225 | +21.8 GiB | 4,311.7 tok/s（19.3s） | 98.8（T1）/ 127.7（T2） | **3/3 原样命中**，`stage_in=240`，T2 前缀命中 **83,225/83,384**（3.31s），跨针求和 ✅ |
| `K2` | **V2 + `ple-FP8` + `DFlash2-Q8` + 视觉（五合一）** | 262,144 | 92–2,114 | **+23.2 GiB** | 994.4 tok/s | **269.2**（数学）/ 164.4（技术）/ 127.9（视觉） | 数学✅ 工具✅ 中英✅ 视觉 OCR✅（3.01s） |
| `K2b` | **V2 + `ple-FP8` + 内置 `MTP` + 视觉** | 262,144 | 92–2,114 | +24.3 GiB | 994.3 tok/s | 193.3（数学）/ **170.9**（技术）/ **148.1**（视觉） | 数学✅ 工具✅ 中英✅ 视觉 OCR✅（**48.2% 接收**，2.81s） |
| `K3` | **V2 + `ple-FP8` + `DFlash2-Q8`（203K 三针，12.4× 显存窗）** | **524,288** | **202,868** | **+22.1 GiB** | **5,941.0 tok/s**（34.1s） | **171.0（T1）/ 209.4（T2）** | **20K / 101K / 178K 3/3 命中**，T2 前缀命中 **202,867/203,041**（2.25s），`7419+9931=17350` ✅ |
| `K3m` | **V2 `NVFP4` + `DFlash2-Q8` + 视觉（完整 1M 上下文）** | **1,048,576** | 92–2,114 | **+23.2 GiB** | 851.6 tok/s | **249.8 tok/s** | 1M + 视觉通过，仍余 **5.9 GiB 显存** ✅ |
| `K3mt` | **V2 `NVFP4` + 内置 `MTP` + 视觉（完整 1M 上下文）** | **1,048,576** | 92–2,114 | +27.7 GiB（`f16` 草稿） | 996.9 tok/s | 143.0（数学）/ 136.2（技术） | 1M + MTP + 视觉 OCR 通过（2.89s）；`--spec-kv-dtype q8_0` 省 ~1.5 GiB |
| `K2s` | **通用单文件 `NVFP4`（无 `--ple`）+ `DFlash2-Q8` + 视觉** | 262,144 | 92–2,114 | **+23.2 GiB** | 840.9 tok/s | **250.0 tok/s** | 与拆包 V2 显存完全一致；视觉 OCR 2.82s ✅ |
| `LMS` | **LM Studio `0.4.30+2`（`CUDA 2.86.0`）+ 单文件 `NVFP4`（`Auto`）+ `DFlash2-Q8` + 视觉** | 32,768 | 92–4,076 | +23.0–24.3 GiB | 708.3 tok/s | **213.1 tok/s**（技术） | 默认 `On-Demand Tensor Loading: Auto`，视觉 OCR 3.72s ✅ |
| `K4` | V1（`BF16Dense`）+ `DFlash2-Q8` | 262,144 | 96 | +23.9 GiB | 890.5 tok/s | 209.5 tok/s | 数学✅ 工具✅ 中英✅ |

### B. 原版 `llama.cpp b13024` 基线及 Variant 1 vs Variant 2 精度对照（`-c 32768 -np 1`）
| 配置 | 净显存 | 数学/推理 `tg` | 技术/代码 `tg` | 预填充 `pp` | 接收率（t0 / t4） | PPL（10K tok，5×2048） |
|---|---:|---:|---:|---:|---|---:|
| V1（`BF16Dense`）+ 视觉（无投机） | +24.2 GiB | 118.8 tok/s | 122.2 tok/s | 671.2 tok/s | — | `3.4640 ± 0.1189`（`0.92 s/pass`） |
| V1 + `DFlash2-BF16`（`n_max=7`） | +24.2 GiB | 198.6 tok/s | 131.4 tok/s | 753.4 tok/s | 42.8% (3.99) / 20.0% (2.39) | — |
| V1 + `DFlash2-Q8_0`（`n_max=7`） | +24.0 GiB | 238.1 tok/s | 149.3 tok/s | 808.1 tok/s | 42.4% (3.96) / 19.5% (2.35) | — |
| V1 + 内置 `MTP`（`n_max=3`） | +24.9 GiB | 146.6 tok/s | 159.7 tok/s | 967.7 tok/s | 60.1% (2.79) / 51.5% (2.54) | — |
| V2（`NVFP4` + `ple-FP8`）+ 视觉（无投机） | **+22.0 GiB** | 156.3 tok/s | 156.2 tok/s | 886.1 tok/s | — | **`3.4440 ± 0.1173`**（`0.78 s/pass`） |
| V2 + 内置 `MTP`（`n_max=3`） | +22.1 GiB | 233.1 tok/s | **188.8 tok/s** | 895.7 tok/s | 65.8% (2.97) / 45.4% (2.36) | — |
| V2 + `DFlash2-BF16`（NVMe 懒加载 PLE） | +22.3 GiB | 292.4 tok/s | 182.2 tok/s | 858.9 tok/s | 42.5% (3.96) / 20.3% (2.41) | — |
| V2 + `DFlash2-BF16`（内存锁 PLE `-lzm off -ot`） | +22.3 GiB | 295.5 tok/s | 185.2 tok/s | 798.1 tok/s | 42.5% (3.96) / 20.3% (2.41) | — |
| **V2 + `DFlash2-Q8_0`（内存锁 PLE）** | **+21.9 GiB** | **296.7 tok/s** | **188.0 tok/s** | 782.6 tok/s | 41.6% (3.92) / 20.1% | — |

**Variant 1 vs Variant 2 核心结论：** 保持全部 120 个 MoE 专家无损 `NVFP4` 与 19.07 GiB PLE 无损 `F8_E4M3`（含完整 `.scale`），仅将稠密层与 MTP 量化为 `Q8_0`，即可做到 **PPL 零劣化（`3.4440` vs `3.4640`）**、**显存净省 2.2 GiB**、**预填充快 +15%**、**裸跑生成快 +28%**。

---

## 7. 从源码编译（Windows / Linux / 任意 CUDA 架构）

1. 克隆本仓库并在 `backends/llamacpp/` 拉取原版 `llama.cpp` `b13024` 标签：
   ```bash
   git clone --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp.git backends/llamacpp
   ```
2. 应用整合补丁（已 dry-run 验证全部 51 个文件 0 冲突）：
   ```bash
   git -C backends/llamacpp apply ../../patches/llamacpp-b13024-kvmem-qwen4.patch
   ```
3. 运行 `build_kvmem_qwen4.cmd`（非 Blackwell 显卡可将 `-DCMAKE_CUDA_ARCHITECTURES=120a` 改为 `89`［RTX 4090］或 `90a`［Hopper］，并按需修改 CUDA / VS BuildTools 路径）。

---

## 8. 仓库结构与致谢

```text
.
├── src/adapter/
│   ├── llama-memory-kvmem-hybrid-idx.{h,cpp}   # 新增：qwen4exp hybrid_idx KVMem 适配层
│   ├── llama-memory-kvmem.{h,cpp}              # qwen4exp 分发、工具续写压力保护、独立原生 MTP remove_logical
│   └── ...
├── tools/
│   ├── llama-kvmem-server.cpp                  # --ple/--shard、-ot、-lzm、DFlash2 n_max=7、token 级 PEG、--reasoning auto
│   ├── kvmem-lane-conversations.h              # 新增：临时/保护分级、protected_clock 逻辑时钟与 /slots 观测字段
│   ├── kvmem-chat-template.h                   # reasoning_effort 与 enable_thinking 自动无冲突联动
│   ├── kvmem-vision.cpp                        # b13024 get_media_marker() 兼容
│   └── llama-kvmem-driver.cpp                  # b13024 common_chat_prompt_part::is_input() 与 pressure_keep 保护段
├── kvmem/
│   ├── include/kvmem/content_cache.hpp         # 新增：临时/保护分级 + 逻辑时钟 GDSF 驻留打分与淘汰引擎
│   └── ...                                     # 上游 KVMem 核心（v0.20.poly1）
├── patches/
│   ├── llamacpp-b13024-kvmem-qwen4.patch       # 面向 llama.cpp b13024 的 KVMem + Qwen4 整合补丁
│   └── llamacpp-b13024-converter-fixes.patch   # 上游 b13024 --ple-only 与 DFlash2 转换器修复
├── launch-scripts/                             # 6 个即用 Windows .bat 启动脚本
├── build_kvmem_qwen4.cmd                       # 可复现 Windows Ninja + CUDA 13.2 构建脚本
└── CMakeLists.txt
```

- 基于 [**kvmem/kvmem**](https://github.com/kvmem/kvmem)（`v0.20.poly1`）与 [**ggml-org/llama.cpp**](https://github.com/ggml-org/llama.cpp)（`b13024`）构建。
- 沿用上游开源协议（`LICENSE`）。
