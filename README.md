# Architecture × Systems — 开源大模型架构演进与 AI Infra 协同图谱

从 **AI Infra / 软硬协同（System-Architecture Co-Design）** 视角，交互式拆解 2023–2026 年国产及全球开源大模型（DeepSeek、Qwen、小米 MiMo、MiniMax、Kimi、GLM、Hunyuan、LLaMA、Mixtral、Gemma）的架构演进与硬件瓶颈应对策略。

**在线演示**：https://xiaono1.github.io/llm-arch-infra/

## 核心内容与交互组件

1. **Chapter 01 · 破局显存与带宽墙**
   - 拆解 GQA → MLA/DSA → Hybrid SWA（小米 MiMo）→ Linear/DeltaNet（MiniMax / Qwen3.5 / Kimi Linear）四条演化路线。
   - **交互式 KV Cache 模拟器**：动态调节上下文长度（4K–1M）、Batch Size、BF16/FP8 精度与对数/线性坐标系，对比 H100 (80GB) / H200 (141GB) 显存红线与单步 HBM3 读取下限。
2. **Chapter 02 · 算力与容量解耦（MoE & EP）**
   - 追踪 MoE 激活参数比从 27.6% 收敛至 3.1% 的演进，解析 Node-Limited Routing、Aux-Loss-Free、PD 分离与小米 MiMo R3 路由回放。
   - **交互式 EP Overlap 时序图**：对比朴素串行 All-to-All 阻塞与双微批次 DualPipe 重叠，支持注入热点专家 Straggler 观察拖尾效应。
3. **Chapter 03 · 榨干硬件算术强度（FP8 · MTP · Roofline）**
   - 剖析 Tile/Block-wise FP8 原生训练、3-Layer MTP 投机解码，以及 DeepSeek-V4 mHC / Engram 等前沿系统信号。
   - **交互式 H100 Roofline 图**：勾选叠加 FP8、KV 压缩与 MTP，直观观察 Decode 工作点向 Compute-Bound 屋顶跃迁。
4. **Chapter 04 · 开源演进全景图谱**
   - 收录 18 个核心开源里程碑，支持按模型家族、技术标签与国产/国际基线快速筛选。

## 本地运行与构建

```bash
npm install
npm run dev
npm run build
```

## 部署说明（GitHub Pages）

项目采用相对路径打包（`base: './'`），已将构建产物发布至 `gh-pages` 分支：
- 在仓库 **Settings → Pages → Build and deployment → Source** 中选择 **Deploy from a branch** → 选择 `gh-pages` 分支 `/ (root)` 即可自动上线。
