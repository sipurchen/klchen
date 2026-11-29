# Gemma4-E4B Local LLM Project · Spec-Experts LLM Research

> **在低規格硬體上運行大型語言模型，並量測 MoE 模型的專家路由**
> Running LLMs on budget hardware and measuring expert routing in a mixture-of-experts model

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![llama-server b8679](https://img.shields.io/badge/llama.cpp-b8679-green.svg)](https://github.com/ggml-org/llama.cpp)
[![Branch](https://img.shields.io/badge/branch-BestSetupLLMs-orange.svg)](https://github.com/sipurchen/klchen/tree/BestSetupLLMs)

---

## 論文 / Thesis

| 語言 | 檔案 |
|------|------|
| 中文 | [docs/thesis_zh.md](docs/thesis_zh.md) |
| English | [docs/thesis_en.md](docs/thesis_en.md) |

內容包含相關研究回顧、七階段系統原型、Gemma4 26B-A4B 的專家路由量測、專家池重放、router LoRA，以及 embedding 與檢索增強的延伸實驗。各部分的證據等級見論文 §6.4。本研究使用生成式 AI 工具協助，揭露內容見論文文末。

---

## 研究總覽 / Studies

| 研究 | 日期 | 狀態 | 文件與程式 |
|---|---|---|---|
| Gemma4 E4B（稠密）本機部署與模型速度比較 | 2026-04 | GT 1030 實測 | [comparison_report](docs/comparison_report.md) |
| 七階段 Spec-Experts 原型 | 2026-06 | 功能測試；準確率與效果未評估 | `monitor/` 等（見專案結構） |
| LocalAI 功能比較 | 2026-09 | 文件調查 | [localai_comparison](docs/localai_comparison.md) |
| Gemma4 26B-A4B 的 VRAM／速度基準 | 2026-09 | GT 1030 實測 | [vram_benchmark](docs/gemma4_26b_a4b_vram_benchmark.md) |
| VLM／Coder／Planner 角色模型篩選 | 2026-09 | GT 1030 實測 | [role_expert_screening](docs/role_expert_screening.md) |
| 專家路由可觀測性與語料設計 | 2026-09 | 規劃文件 | [visibility_plan](docs/expert_routing_visibility_plan.md)、[corpus_design](docs/expert_affinity_corpus_design.md)、[test_plan](docs/test_plan_vram_opt_streaming_experts.md) |
| 類型親和（Tier 1）、逐 token 局部性（Tier 2）、專家池重放 | 2026-11 | gx10 受限條件實測，部分於 GT 1030 重放 | 論文 §5.3–§5.5；`scripts/tier2_locality.py`、`scripts/pool_replay.py` |
| 以 router LoRA 縮小專家集合（H2） | 2026-11 | gx10 實測，留出與全新 session | [h2_adapter_plan](docs/h2_adapter_plan_2026-11-14.md)；`scripts/h2_*.py` |
| Embedding 選池、路由指紋、檢索增強回答 | 2026-11 | gx10 實測，判準預先登記 | [研究規劃與驗收](docs/embedding_research_plan_2026-11-19.md)、[RAG 架構](docs/rag_architecture_2026-11-19.md)、`docs/embedding_plan/evidence/` |
| RTX 2050 部署 | 2026-04 | 規劃文件，未實測 | [RTX2050 plan](docs/RTX2050_LLM_Harness_Plan.md) |

### 假設與判定

| 假設 | 內容 | 結果 | 判定 |
|---|---|---|---|
| H1 | 相鄰 token 專家集合交集機率 ≥ 0.85 | 0.915（均勻隨機 0.412；打亂順序 0.737） | 支持 |
| H2 | router LoRA 使專家集合縮小 ≥ 30%，top-1 一致率 ≥ 0.85，ΔNLL ≤ 0.15 | 留出：−33.2%、0.843、+0.043；全新：−27.5%、0.835、+0.103 | 基本支持（非常接近三項同時成立；門檻為研究假設值） |
| H3 | 區塊邊界類型預取的命中率高於 token 層級 LRU | C=57：0.940 對 0.939 | 尚未觀察到優勢 |
| H4 | embedding 選池優於手工類型池 | 固定池 C≥48：+0.02～+0.025；C=32：+0.012；允許補載時無差異 | 尚未觀察到優勢 |
| H4c | embedder 每 chunk ≤ 1.0 s 且 ≤ 300 MiB | bge-small 0.7 s、392 MiB（gx10 CUDA 版） | 延遲達成，記憶體未達成 |
| H5 | 路由指紋選池與下一層預測優於基準 | C1 +0.094、C2 +0.214 | 支持 |
| H6 | 檢索 hit@3 ≥ 0.85，且端到端提升 ≥ 0.20（新增 ≤ 1024 token） | hit@3：BM25 0.650、最佳 embedding 0.525；端到端 +0.40～+0.56 | 部分支持 |

### 專家路由量測（Gemma4 26B-A4B）

語料為 10 個自生成對話 session（逐 token 序列約 6.8 萬 token；累計計數約 204 萬 token）。

| 研究項目 | 結果 |
|---|---|
| 各類型專家集合大小（涵蓋 90% 路由質量，每層 128 個） | reasoning 62、code 49、factual 50、creative 52 |
| 類型分離度（組間／組內比，層中位數） | reasoning／code 6.67、code／factual 10.32、reasoning／factual 2.25；含 creative 的組合 0.55–1.47 |
| 相鄰 token 局部性，GT 1030 重放前 1280 token | 0.910（與 gx10 專家使用矩陣相關 0.9972） |
| 專家池命中率（每層 57 個） | 類型預取 0.940、LRU 0.939、固定類型池 0.865 |
| 只動 attention／稠密 MLP 的 LoRA | 專家集合大小變化 0% |

量測以 ctypes 自 llama.cpp 讀取各層路由器 top-k（`affinity_pipeline/tier2_ctypes.py`）。復現指令見論文附錄 C，原始紀錄在 `tools/slice_runner/runs/S8/`。

### Embedding 延伸（12 個 session 留一法；24 題端到端）

| 研究項目 | 結果 |
|---|---|
| 路由指紋固定池 vs 類型池（C=57） | 0.914 vs 0.865 |
| 檢索增強後的 24 題關鍵事實平均分 | 0.076 → 0.53～0.63；只取前 2 段時新增 prompt 最大 703 token，+0.40～+0.43 |
| 文件檢索 hit@3（40 題） | BM25 0.650、Qwen3-Embedding-0.6B 0.525 |
| `multilingual-e5-small` 英文題 hit@3 0.10 的診斷 | 前綴、截斷、跨語言偏差皆非原因；向量空間對比度最低；原因部分查明 |

復現指令見論文附錄 D。速度與記憶體為 gx10 的量測，目標機器需另行量測。

---

## 七階段系統原型 / Seven-Phase Prototype

Phase 4 的專家路由有實測；其餘階段目前僅完成功能層級的測試。

### Phase 1 — 外部多訊號監控器 (External Multi-Signal Monitor)

**模組：** `monitor/` · **示範：** `tests/phase1_monitor_demo.py`

三個偵測器並行作用於 llama-server SSE token 串流：

| 偵測器 | 優先權 | 訊號 | 閾值 |
|-------|------|------|-----|
| 角色標籤有限狀態機（`<think>`, ` ``` `, `# `） | 10（最高） | 確定性，立即發射 | 無 |
| Shannon 熵驟降監控器 | 5 | ΔH > θ_H | θ_H = 0.35, 窗口 W=8 |
| 困惑度 z 分數尖峰監控器 | 3 | z_i > z_θ | z_θ = 2.0, 窗口 W=10 |

**訊號融合規則：**

$$\text{emit}(c_i) \iff |i - i_{\text{last}}| \geq W_m \;\land\; [\text{role-tag} \;\lor\; |\mathcal{C}_i^{W_m}| \geq 2], \quad W_m = 12$$

**驗證狀態：** 以手寫輸入的功能測試通過；2026-06 有一次 GT 1030 即時執行紀錄（5.1 tok/s，原始輸出未保存）。沒有標註資料，偵測的精確率與召回率未知。

---

### Phase 2 — 三層 KV 快取卸載 (Three-Tier KV Cache Offload)

**模組：** `kv/kv_offload_manager.py`, `kv/kv_serializer.py`

$$\text{VRAM}(56\text{MB}) \xrightarrow{\text{LRU}} \text{RAM}(512\text{MB}) \xrightarrow{\text{LRU}} \text{Disk}(\texttt{.kvbin})$$

**`.kvbin` 格式：** 64 位元組標頭（KVBN 魔數 + session\_id + chunk\_id + layer範圍 + dtype/shape）+ 原始 fp16 張量

**LRU 驅逐代價：**

$$\text{cost}(C_i) = \frac{\text{age}(C_i) \cdot \text{size}(C_i)}{\pi(C_i)}, \quad \pi_{\text{code}}=1.5 > \pi_{\text{factual}}=1.2 > \pi_{\text{creative}}=0.8 > \pi_{\text{reasoning}}=0.5$$

**容量設定：** VRAM 2K + RAM 4K + 磁碟 12K tokens（設定值加總，非實測可用上下文）。僅以合成張量測試。

---

### Phase 3 — 方向性引導 (Directional Steering)

**模組：** `spec_experts/directional_steering.py`

四層無梯度引導代理（無需修改模型權重）：

| 層次 | 機制 | 效果 |
|------|------|------|
| 複合系統提示 | 按 α 排序正向示例 | 語義方向引導 |
| 溫度調整 | reasoning/code: −0.2; creative: +0.3 | 確定性/創意控制 |
| 對數機率偏置 | $\ell'_j = \ell_j + b_j$ | Token 分佈塑形 |
| 前綴預熱 | 前置概念激活 token | 即時方向觸發 |

**概念提示庫：** `code_quality`、`reasoning`、`creative`、`factual`、`concise`（α 只決定提示排列順序）。引導對輸出的效果未量測。

---

### Phase 4 — 專家 RAM 池（MoE）(Expert RAM Pool)

**模組：** `spec_experts/expert_ram_pool.py` · **重放：** `scripts/pool_replay.py`

在每個 MoE 層維持一個固定容量的專家池，比較三種策略：token 層級 LRU、每類型固定池、區塊邊界類型預取加 LRU。Gemma4 26B-A4B 的真實路由重放顯示類型預取與 LRU 的命中率相當（見上方假設表）。程式中 Mixtral 與 DeepSeek 的類型專家集合是示範用的設定值，不是量測結果。

**實測（GT 1030）：** `-ngl 10 -c 16384` 使用 1682 MiB VRAM，解碼 4.22 tok/s（專家 FFN 在 CPU，受 DDR3 頻寬限制）。方法與 ngl／ctx 對照見 [docs/gemma4_26b_a4b_vram_benchmark.md](docs/gemma4_26b_a4b_vram_benchmark.md)。

---

### Phase 5 — 邊緣 VLM 路由器 (Edge VLM Router)

**模組：** `edge/vlm_router.py`

跨設備多模態視覺-文字路由：

| 設備 | 模型 | 後端 | ngl | VRAM | FPS（預設估計值，未實測） |
|------|------|------|-----|------|-----|
| GT 1030 | moondream-2B Q4_K_M | Vulkan | 8 | 800 MB | 1.5 |
| Jetson Nano | MobileVLM-1.7B Q4 | CUDA | 32 | 2 GB | 10.0 |
| Android | LLaVA-Phi-1.5 Q4 | CPU | 0 | — | 5.0 |
| ARM 攝影機 | moondream-2B Q4 | CPU | 0 | — | 2.0 |

路由邏輯：圖像輸入 → VLM 推理（POST `/completion` + base64 圖像）；純文字 → 文字 LLM

---

### Phase 6 — Mac M4 Metal 專家池 (UMA Expert Pool)

**模組：** `mac_m4/metal_expert_pool.py`

設計與容量估算；研究期間沒有該設備。

| 項目 | 數值 | 性質 |
|------|------|------|
| UMA 頻寬 | 120 GB/s | 廠商規格 |
| NVMe 單一專家載入 | 0.82 GB ÷ 7 GB/s ≈ 117 ms | 估算（DeepSeek-V3） |
| 33 個專家常駐 | 約 27 GB，可放入 32 GB | 估算；覆蓋率未量測 |

---

### Phase 7 — 自迴圈蒸餾 (Self-Loop Distillation)

**模組：** `agi/self_loop.py`

```
[任務] → [專家路由] → [LLM 生成] → [品質評分] → [蒸餾 JSONL]
                                          ↓
                                 [LoRA 適配器 EMA 更新]
                                 q_t = 0.3·q_new + 0.7·q_{t-1}
                                          ↓
                               [適配器池選擇最優適配器]
                                    ↑______回饋______↑
```

**品質評分（區塊類型特定）：**
- Code: def/class/import 存在(0.4) + 長度>100(0.3) + 行數>3(0.3)
- Reasoning: 詞數>50(0.4) + 連接詞(0.3) + 句數>3(0.3)

**高品質樣本（Q ≥ 0.7）匯出為 JSONL 訓練數據**

**驗證狀態：** 評分、匯出與趨勢函式的功能測試通過；完整迴圈未執行，沒有品質改善的實驗結果。

---

## 硬體環境 / Hardware

| 元件 | 規格 |
|------|------|
| CPU | Intel Core i5-4460 (4 核心, 3.2 GHz, Haswell, 2013) |
| GPU | NVIDIA GeForce GT 1030 (2 GB GDDR5, Pascal sm_61) |
| RAM | 34 GB DDR3 (雙通道, ~17 GB/s 頻寬) |
| OS | Windows 10 Pro 22H2 (19045) |
| 推論引擎 | Ollama v0.20.0 + llama-server b8679 (Vulkan) |
| VRAM 預算 | 850 MB（關閉 Chrome+Edge，保持 LINE 開啟） |

---

## 最終測試結果 / Benchmark Results

> 測試日期：2026-04-08 · 硬體：i5-4460 + GT 1030 + 34 GB DDR3

### 速度比較

| 模型 | 摘要 tok/s | 同義詞 tok/s | 聊天 tok/s | **平均** |
|------|-----------|------------|-----------|---------|
| Gemma3 1B (Ollama) | 21.5 | 13.75 | 21.96 | **19.1** |
| DeepSeek-r1 1.5B (Ollama) | 14.98 | 11.51 | 11.13 | **12.5** |
| Gemma4 E4B (llama-server) | 1.42 | 2.19 | 2.09 | **1.9** |

### Spec-Experts 原型的功能測試

| 組件 | 測試輸入 | 結果 |
|------|------|---------|
| RoleTagParser | 兩段手寫文字 | 4 與 6 個邊界 |
| PerplexitySpikeMonitor | 人工設定的對數機率序列 | 6 個尖峰事件（z 2.2–407.2） |
| SignalFusion | 6 個人工候選 | 發射 4 個 |
| Phase 2–7 | 合成或手寫輸入 | 程式可執行（`tests/phase2_7_demo.py`） |
| 即時監控與 7 項整合測試 | GT 1030 + Qwen3-1.7B（2026-06） | 紀錄為通過；原始輸出未保存 |

---

## 模型清單 / Models

| 模型 | 大小 | 架構 | 後端 |
|------|------|------|------|
| `gemma3:1b` | 777 MB | Dense 29 層 | Ollama |
| `deepseek-r1:1.5b` | 1.04 GB | Dense 30 層 + 推理鏈 | Ollama |
| `Gemma4 E4B` (bartowski Q4_K_M) | 5.03 GB | Dense 42 層, 7.5B | llama-server |
| **`Gemma4 26B-A4B` (Q4_K_M)** | 17 GB | **MoE 128 experts/層, top-8, 30 層** | llama-server（本機實測 4.22 tok/s） |
| Qwen3-1.7B (Spec-Experts 示範) | ~1.1 GB | Dense | llama-server |
| Mixtral-8x7B Q2_K (論文 Phase 4 目標，本機未持有) | ~15 GB | MoE 8 experts | llama-server |
| DeepSeek-Coder-V2-Lite Q4 (論文 Phase 4，本機未持有) | ~10 GB | MoE 64 experts | llama-server |
| moondream-2B Q4 (Phase 5 GT 1030) | ~1.2 GB | VLM | llama-server Vulkan |

---

## 專案結構 / Project Structure

```
├── monitor/  segmentor/          # Phase 1: 熵、困惑度、角色標籤、訊號融合、區塊分類
├── kv/                           # Phase 2: .kvbin 序列化、三層 LRU
├── spec_experts/                 # Phase 3-4: 引導、專家 RAM 池、FastAPI 控制器 :8090
├── edge/  mac_m4/  agi/          # Phase 5-7
├── affinity_pipeline/            # 語料生成、Tier 2 量測、共用 embedder 封裝
├── scripts/                      # 量測、重放、H2 訓練、embedding 與 RAG 評估
├── config/                       # 機器設定、llama.cpp 結構位移
├── data/                         # 路由語料（v2；v1 已棄用）、RAG 題目與 chunk
├── tools/slice_runner/           # 受限主機上的白名單執行器與實驗紀錄
├── tests/                        # 原型示範、affinity_pipeline 與 embedding 單元測試
├── docs/                         # 論文（中英）、研究規劃、基準與證據
├── api/  agents/  backend/       # OpenAI 相容伺服器、代理節點、Vulkan 基準腳本
└── bin/llama-cpp/                # llama-server 執行檔（下載方式見 bin/README.md）
```

---

## 調校理論基礎 / Theoretical Foundation

### 1. 記憶體頻寬瓶頸

```
理論最大 tok/s = 記憶體頻寬 / 模型大小
DDR3 i5-4460   = 17 GB/s（假定有效頻寬） ÷ 5.03 GB = 3.4 tok/s
GT 1030 VRAM   = 48 GB/s ÷ 5.03 GB = 9.5 tok/s
```

### 2. Q4_K_M 量化

```
原始 FP16: 7.5B × 2 bytes = 15 GB
Q4_K_M:   7.5B × 0.67 bytes = 5.03 GB（KV 矩陣保持 6-bit）
```

### 3. Shannon 熵語義偵測

$$H_i = -\sum_{j=1}^k \tilde{p}_j \ln \tilde{p}_j, \quad \tilde{p}_j = \frac{\exp(\ell_j)}{\sum_{j'}\exp(\ell_{j'})}$$

設計假設：低 H 多見於程式碼與結構化輸出，高 H 多見於推理與創意，驟降表示狀態轉換（未以標註資料檢驗）。

### 4. CPU 親和性

```
策略：Python → 核心 0+1；Ollama/llama-server → 核心 2+3
防止 OS 排程器因全核心 LLM 佔用而造成螢幕黑屏
```

### 5. Gemma4 26B-A4B 在 GT 1030 上的實測

Gemma4 26B-A4B（Q4_K_M 17 GB；30 層、每層 128 個 experts、每 token 啟用 8 個）於本機（i5-4460 + GT 1030 2 GB，llama-server b8679 Vulkan）實測：

- VRAM/ngl 預算：`-ngl 10 -c 16384` = 1682 MiB、`-ngl 11 -c 8192` = 1672 MiB（皆 <1.7 GB）；ngl 超過即 OOM。
- 吞吐：decode **4.22 tok/s**（expert FFN 全部留 CPU，受 DDR3 頻寬限制）。
- Expert 路由量測：以 `llama-imatrix` 讀出每層 128 個 experts 的實際路由次數（詳見上方「研究總覽」）。
- 詳見 [vram_benchmark](docs/gemma4_26b_a4b_vram_benchmark.md)、[corpus_design](docs/expert_affinity_corpus_design.md)。

---

## 快速開始 / Quick Start

### Phase 1-7 完整示範（離線，無需 llama-server）

```bash
git clone https://github.com/sipurchen/klchen
cd klchen
git checkout BestSetupLLMs

# Phase 2-7 結構驗證（不需要模型文件）
python tests/phase2_7_demo.py
```

### Phase 1 即時示範（需要 llama-server）

```bash
# 啟動 llama-server（任意支援 n_probs 的模型）
bin\llama-cpp\llama-server.exe -m <GGUF_PATH>\qwen3-1.7b.gguf \
  -ngl 8 -c 2048 --port 8080

# 執行 Phase 1 監控器
python tests/phase1_monitor_demo.py
```

### 整合測試

```bash
# 需要 FastAPI 控制器在 :8090
python tests/spec_experts_test.py
```

### 單元測試（量測與 embedding 程式）

```bash
python -m pytest tests/affinity_pipeline tests/embedding
```

### Gemma4 基礎 Benchmark

```bash
ollama serve
python tests/benchmark_all_models.py
```

---

## 問題排查過程 / Troubleshooting Journey

### 問題 1：Ollama 造成 CPU 100% 過載

**根本原因：** Ollama 預設使用所有 4 個核心，與 Python benchmark 進程競爭。

**解決：**
```python
psutil.cpu_affinity([2, 3])  # llama-server 固定至核心 2+3
```

### 問題 2：Gemma4 via Ollama 只有 0.04 tok/s

**根本原因：** Ollama blob 是合併多模態 GGUF（2131 tensors，9.1 GB），標準 llama.cpp 只認識 720 個文字 tensors。**解決：** 下載 [bartowski 純文字 GGUF](https://huggingface.co/bartowski/google_gemma-4-E4B-it-GGUF)（720 tensors，5.03 GB）。

### 問題 3：Vulkan 記憶體分配失敗（2.15 GB 單次分配）

**根本原因：** embedding table（262144 vocab × 2560 embed × Q4_K_M ≈ 745 MB）需要 2.15 GB 連續 Vulkan buffer，超過 2 GB VRAM。**解決：** `-ngl 0`（純 CPU 模式）。

### 問題 4：Gemma4 回應全為空白（thinking mode）

**根本原因：** chat template 預設 `<|think|>` token，所有 token 進入 `reasoning_content`。**解決：** 改用 `/completion` 端點並手動構造 prompt（不含 `<|think|>`）。

### 問題 5：DeepSeek-r1 回應空白

**解決：** 給予 3× token budget + `re.sub(r"<think>.*?</think>", "", text)`。

### 問題 6：GT 1030 Flash Attention 自動停用

**原因：** CPU/GPU 混合設備分割，QKV tensor 在 CPU，Flash Attention tensor 在 Vulkan0，設備不一致。Mac M4 UMA 無此問題。

---

## 硬體升級方向 / Hardware Upgrade Path

只有第一列經過實測；其他平台未取得，不列速度估計。

| 平台 | 記憶體頻寬 | 狀態 |
|------|-----------|------|
| i5-4460 + GT 1030 2 GB（現況） | DDR3（假定有效 17 GB/s） | Gemma4 E4B 約 2 tok/s；26B-A4B 4.22 tok/s |
| RTX 2050 4 GB | GDDR6（廠商規格） | [規劃](docs/RTX2050_LLM_Harness_Plan.md)，未實測 |
| Mac Mini M4 32 GB | UMA 120 GB/s（廠商規格） | 設計估算，未實測 |

---

## FastAPI 多代理架構 / Multi-Agent Architecture

`spec_experts/controller.py`（:8090）+ `api/gemma4_api_server.py`（:8000）：

| 代理 | 用途 | Phase 整合 |
|------|------|-----------|
| `general` | 一般問答 | P1 邊界偵測 + P3 引導 |
| `coder` | 程式碼生成/除錯 | P1 code 邊界 + P4 code 專家 |
| `analyst` | 分析與洞察 | P1 reasoning 邊界 + P3 factual 引導 |
| `translator` | 語言翻譯 | P3 factual 引導 |
| `vision` | 圖像分析 | P5 VLM 路由 |
| `planner` | 計畫制定 | P1 reasoning 邊界 + P7 自迴圈 |

---

## 參考文獻 / References

完整參考文獻（含 MoE 卸載、專家預測、路由分析、路由微調、KV 快取與檢索等相關研究）見論文 §2.8 與文末：[中文](docs/thesis_zh.md)、[English](docs/thesis_en.md)。與本研究最接近的幾項：

| 主題 | 來源 |
|------|------|
| 專家卸載與 LRU 快取 | Eliseev & Mazur, [arXiv:2312.17238](https://arxiv.org/abs/2312.17238) |
| 稀疏感知專家快取 | MoE-Infinity, [arXiv:2401.14361](https://arxiv.org/abs/2401.14361) |
| 局部路由一致性 | Liang et al., [arXiv:2505.16056](https://arxiv.org/abs/2505.16056) |
| 快取替換策略比較 | SpecMD, [arXiv:2602.03921](https://arxiv.org/abs/2602.03921) |
| 路由器微調提升專家重用 | ReMoE, [arXiv:2605.27081](https://arxiv.org/abs/2605.27081) |
| 微調使專家使用集中 | MELINOE, [arXiv:2602.11192](https://arxiv.org/abs/2602.11192) |
| 路由器 LoRA 與剪枝 | Janati et al., [arXiv:2608.07890](https://arxiv.org/abs/2608.07890) |

---

## Changelog

### v2.3.0 (2026-11-29) — 文獻回顧與證據標示修訂
- 論文相關研究改寫並擴充，參考文獻重新核對；移除經查核與敘述不符的專利清單
- 更正先前版本中以手寫輸入或寫死數列產生、卻列為實驗結果的數字（Phase 1、6、7），並更正 Mixtral 激活參數量、Qwen3-1.7B KV 用量、熵的對數底與品質評分公式
- AI 工具由作者欄改列於「生成式 AI 使用揭露」
- README 重整，補上研究總覽、假設判定與角色模型篩選等項目

### v2.2.0 (2026-11-22) — Embedding 輔助研究
- 新增 embedding 選池、路由指紋、檢索增強回答的離線與端到端評估（`scripts/a_embedding_pools.py`、`routing_fingerprint_eval.py`、`embed_cost.py`、`eval_rag_retrieval.py`、`rag_e2e.py`）
- 新增共用 embedder 封裝 `affinity_pipeline/embedding_io.py`；論文新增 §3.10、§4.5、§5.8、§5.9 與附錄 D
- 補跑檢索增強的前 2 段配置（`rag_e2e.py --top-k`）與 `multilingual-e5-small` 英文題異常診斷（`scripts/e5_diagnose.py`）

### v2.1.0 (2026-11-15) — 專家路由量測與 LoRA 專家集合縮小
- 新增逐 token 專家序列量測（Tier 2）、專家池策略重放、router LoRA 與補償 adapter
- 論文改為學術論文格式（中英文）

### v2.0.0 (2026-06-26) — Spec-Experts Phase 1-7 完整實作
- ✅ Phase 1：外部監控器（熵 + PPL z 分數 + 角色標籤 FSM）
- ✅ Phase 2：三層 KV 卸載（VRAM/RAM/Disk + .kvbin 格式）
- ✅ Phase 3：方向性引導（系統提示代理 + 溫度調整 + 對數機率偏置）
- ✅ Phase 4：MoE 專家 RAM 池（Mixtral-8x7B + DeepSeek-Coder-V2-Lite）
- ✅ Phase 5：邊緣 VLM 路由器（GT 1030 + Jetson + Android + ARM）
- ✅ Phase 6：Mac M4 Metal 專家池（Flash Attn + NVMe 分頁 + UMA 釘選）
- ✅ Phase 7：自迴圈（LoRA 適配器池 + 串流蒸餾 + EMA 品質更新）
- ✅ 論文初稿（中英文）

### v1.1.0 (2026-05-14)
- 新增 `Others_AI.MD`：Mac Mini M4 32GB 平台規劃
- 新增 `UserCommand.MD`：跨平台使用者指令速查手冊

### v1.0.0 (2026-04-08)
- llama-server b8679 Vulkan backend for Gemma4 E4B（50× 提速：0.04 → 2 tok/s）
- DeepSeek `<think>` 剝除修正
- Gemma4 thinking-mode 繞過
- CPU 過載防護（親和性 + 順序執行）
- Phase 1-3 基礎設施測試
- FastAPI 多代理伺服器（6 代理）

---

## License

Apache 2.0 — See [LICENSE](LICENSE) for details.

> 本專案在生成式 AI 工具協助下開發，詳見論文的揭露一節。  
> Developed with the assistance of generative AI tools; see the disclosure section of the thesis.
