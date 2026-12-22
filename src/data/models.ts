export type ModelFamily =
  | 'DeepSeek'
  | 'Qwen'
  | 'Xiaomi MiMo'
  | 'MiniMax'
  | 'Kimi'
  | 'GLM'
  | 'Hunyuan'
  | 'Global Baseline';

export type TechTag =
  | 'GQA'
  | 'MLA'
  | 'Linear / Hybrid'
  | 'SWA Hybrid'
  | 'Sparse Attention'
  | 'Fine-Grained MoE'
  | 'FP8'
  | 'MTP';

export interface ModelMilestone {
  id: string;
  name: string;
  family: ModelFamily;
  origin: 'CN' | 'Global';
  date: string;
  year: number;
  totalParams: string;
  activeParams: string;
  activeRatio: string;
  contextLength: string;
  attentionType: string;
  tags: TechTag[];
  headline: string;
  infraInsight: string;
  keyNumbers: string[];
}

export const MODEL_FAMILIES: ModelFamily[] = [
  'DeepSeek',
  'Qwen',
  'Xiaomi MiMo',
  'MiniMax',
  'Kimi',
  'GLM',
  'Hunyuan',
  'Global Baseline',
];

export const TECH_TAGS: TechTag[] = [
  'MLA',
  'Linear / Hybrid',
  'SWA Hybrid',
  'Sparse Attention',
  'Fine-Grained MoE',
  'FP8',
  'MTP',
  'GQA',
];

export const MODEL_MILESTONES: ModelMilestone[] = [
  {
    id: 'llama-2-3',
    name: 'LLaMA 2 / Llama 3',
    family: 'Global Baseline',
    origin: 'Global',
    date: '2023.07 – 2024.04',
    year: 2023,
    totalParams: '70B / 405B',
    activeParams: '70B / 405B',
    activeRatio: '100% Dense',
    contextLength: '4K → 128K',
    attentionType: 'GQA (8 KV Heads)',
    tags: ['GQA'],
    headline: '确立开源 Dense Transformer + GQA 工业基线',
    infraInsight:
      '将 MHA 收敛为 Grouped-Query Attention（如 64Q:8KV），使长序列 Decode 阶段的 KV Cache 显存与 HBM 读取带宽同步下降 8×，成为后续两年开源模型与推理引擎（vLLM/SGLang）的默认参照系。',
    keyNumbers: ['8× KV 带宽压缩', 'Pre-RMSNorm + SwiGLU', 'TP8/FP8 推理标杆'],
  },
  {
    id: 'mixtral-8x7b',
    name: 'Mixtral 8×7B',
    family: 'Global Baseline',
    origin: 'Global',
    date: '2023.12',
    year: 2023,
    totalParams: '46.7B',
    activeParams: '12.9B',
    activeRatio: '27.6%',
    contextLength: '32K',
    attentionType: 'GQA + SWA',
    tags: ['GQA'],
    headline: '开源粗粒度 MoE 破冰，证明稀疏路由的推理性价比',
    infraInsight:
      '采用 8 选 2 粗粒度专家设计，以 13B 级别的 FLOPs 追平 70B Dense 效果，但也暴露了粗粒度专家容量受限、单机显存全量驻留权重导致小 Batch Decode 依然受限于权重 HBM 带宽的经典矛盾。',
    keyNumbers: ['Top-2 / 8 Experts', '12.9B 激活 FLOPs', '开启开源 EP 实践'],
  },
  {
    id: 'deepseek-v2',
    name: 'DeepSeek-V2',
    family: 'DeepSeek',
    origin: 'CN',
    date: '2024.05',
    year: 2024,
    totalParams: '236B',
    activeParams: '21B',
    activeRatio: '8.9%',
    contextLength: '128K',
    attentionType: 'MLA (d_c=512)',
    tags: ['MLA', 'Fine-Grained MoE'],
    headline: '首发 MLA 低秩 KV 压缩 + 细粒度共享专家 MoE',
    infraInsight:
      '首次把 KV Cache 投影到 512 维低秩潜空间并通过矩阵吸收（Weight Absorption）避开显式解压，直接削减 93.3% KV Cache 占用，极大提升大 Batch 推理并发上限；同时确立“共享专家 + 细粒度路由专家”新范式。',
    keyNumbers: ['93.3% KV Cache 压缩', '160 Routed + 2 Shared', '吞吐提升 5.76×'],
  },
  {
    id: 'gemma-2-3',
    name: 'Gemma 2 / Gemma 3',
    family: 'Global Baseline',
    origin: 'Global',
    date: '2024.06 – 2025.03',
    year: 2024,
    totalParams: '27B',
    activeParams: '27B',
    activeRatio: '100% Dense',
    contextLength: '8K → 128K',
    attentionType: 'Local SWA : Global (1:1 → 5:1)',
    tags: ['GQA', 'SWA Hybrid'],
    headline: '验证局部滑动窗口与全局注意力大比例交替可行性',
    infraInsight:
      '从 Gemma 2 的 1:1 演进到 Gemma 3 的 5:1 局部/全局交替配比（窗口 1024），将长文本 KV Cache 显存压降至全注意力的约 1/6，为后续超大规模混合 SWA 架构提供了重要实验信号。',
    keyNumbers: ['5:1 局部/全局配比', '1024 Token 局部窗口', '长文本 KV 骤降'],
  },
  {
    id: 'qwen25-72b',
    name: 'Qwen2.5-72B',
    family: 'Qwen',
    origin: 'CN',
    date: '2024.09',
    year: 2024,
    totalParams: '72.7B',
    activeParams: '72.7B',
    activeRatio: '100% Dense',
    contextLength: '128K',
    attentionType: 'GQA (64Q : 8KV)',
    tags: ['GQA'],
    headline: 'Dense + GQA 架构的工程成熟度与生态标杆',
    infraInsight:
      '高度规整的 Dense + GQA 结构（含 QKV Bias 与 YaRN 长度外推）对 Tensor Parallelism、FP8/INT4 量化与各类国产加速卡极其友好，成为众多企业推理吞吐基准测试与蒸馏教师模型的核心底座。',
    keyNumbers: ['64Q : 8KV GQA', '18T Tokens 预训练', '推理生态高度标准'],
  },
  {
    id: 'hunyuan-large',
    name: 'Hunyuan-Large',
    family: 'Hunyuan',
    origin: 'CN',
    date: '2024.11',
    year: 2024,
    totalParams: '389B',
    activeParams: '52B',
    activeRatio: '13.4%',
    contextLength: '256K',
    attentionType: 'GQA + 跨层 KV 共享',
    tags: ['GQA', 'Fine-Grained MoE'],
    headline: '早期超大规模开源 MoE 探索，引入跨层 KV 复用',
    infraInsight:
      '在 389B MoE 中引入跨层 KV Cache 共享（CLA 思路）与共享专家机制，在不改写核心 Attention 算子的前提下直接砍半 KV 显存占用，兼顾长上下文容量与集群部署成本。',
    keyNumbers: ['389B / 52B MoE', '跨层 KV 缓存复用', '256K 原生上下文'],
  },
  {
    id: 'deepseek-v3',
    name: 'DeepSeek-V3 / R1',
    family: 'DeepSeek',
    origin: 'CN',
    date: '2024.12 – 2025.01',
    year: 2025,
    totalParams: '671B',
    activeParams: '37B',
    activeRatio: '5.5%',
    contextLength: '128K',
    attentionType: 'MLA (d_c=512)',
    tags: ['MLA', 'Fine-Grained MoE', 'FP8', 'MTP'],
    headline: '原生 FP8 细粒度量化 + DualPipe 重叠 + MTP，重写 AI Infra 教科书',
    infraInsight:
      '系统与架构极致协同的里程碑：1×128/128×128 分块 FP8 训练榨干 Hopper 算力；无辅助损失动态偏置解决 EP 负载不均；Node-Limited Routing（≤4 节点）配 DualPipe/DeepEP 将跨机 All-to-All 通信几乎完全藏在计算之后；MTP 同时赋能投机解码。',
    keyNumbers: ['256 Routed + 1 Shared', 'Tile-wise FP8 训练', '2.788M H800 GPU·h'],
  },
  {
    id: 'minimax-01-m1',
    name: 'MiniMax-01 / M1',
    family: 'MiniMax',
    origin: 'CN',
    date: '2025.01 – 2025.06',
    year: 2025,
    totalParams: '456B',
    activeParams: '45.9B',
    activeRatio: '10.1%',
    contextLength: '1M (外推 4M)',
    attentionType: '7:1 Lightning Attention + Softmax',
    tags: ['Linear / Hybrid', 'Fine-Grained MoE'],
    headline: '首个大规模开源混合线性注意力模型，击穿百万上下文与长 CoT 算力墙',
    infraInsight:
      '每 8 层中 7 层采用 O(N) 硬件分块友好型 Lightning Attention（块内并行计算、块间线性传递固定状态），仅 1 层保留 Softmax 注意力。相比同级全注意力模型，在 100K+ 长思维链（M1）推理与 RL Rollout 中 FLOPs 降低 75% 以上。',
    keyNumbers: ['7:1 线性/全注意力', '1M 原生 / 4M 外推', 'O(1) 线性状态显存'],
  },
  {
    id: 'llama-4',
    name: 'Llama 4 Scout / Maverick',
    family: 'Global Baseline',
    origin: 'Global',
    date: '2025.04',
    year: 2025,
    totalParams: '109B / 400B',
    activeParams: '17B',
    activeRatio: '4.3% – 15.6%',
    contextLength: '1M – 10M',
    attentionType: 'iRoPE (交错 NoPE + 局部分块)',
    tags: ['GQA', 'Fine-Grained MoE'],
    headline: '国际开源全面转向 MoE，以 iRoPE 交错无位置编码层冲击千万上下文',
    infraInsight:
      'Scout（16 专家）与 Maverick（128 专家 + 共享专家）告别纯 Dense 路线；采用交错 NoPE 层 + 局部 Chunked Attention，使单张 H100（INT4 量化）即可跑通超长上下文推理。',
    keyNumbers: ['17B 激活参数', 'iRoPE 交错层设计', '最高 10M 上下文'],
  },
  {
    id: 'glm-45',
    name: 'GLM-4.5',
    family: 'GLM',
    origin: 'CN',
    date: '2025.07',
    year: 2025,
    totalParams: '355B',
    activeParams: '32B',
    activeRatio: '9.0%',
    contextLength: '128K',
    attentionType: 'GQA + QK-Norm',
    tags: ['GQA', 'Fine-Grained MoE', 'MTP'],
    headline: '面向 Agentic 工作流的深度窄宽比 MoE 与 MTP 协同优化',
    infraInsight:
      '相比早期扁平宽模型，GLM-4.5 倾向更深层数与适中隐藏维度的 MoE 结构，并集成 MTP 投机解码与更稳健的路由策略，针对多轮 Tool-Call / Prefix Cache 命中率高的 Agent 推理场景优化端到端延迟。',
    keyNumbers: ['355B / 32B MoE', '深度窄宽比结构', '集成 MTP 加速解码'],
  },
  {
    id: 'deepseek-v32-dsa',
    name: 'DeepSeek-V3.2 (DSA)',
    family: 'DeepSeek',
    origin: 'CN',
    date: '2025.09',
    year: 2025,
    totalParams: '671B',
    activeParams: '37B',
    activeRatio: '5.5%',
    contextLength: '128K+',
    attentionType: 'MLA + DSA (Lightning Indexer)',
    tags: ['MLA', 'Sparse Attention', 'Fine-Grained MoE', 'FP8', 'MTP'],
    headline: '在 MLA 上叠加细粒度稀疏注意力 DSA，破解长文本二次算力瓶颈',
    infraInsight:
      '即使 MLA 压小了 KV Cache，128K+ Prefill/Decode 的全量点积仍面临 O(N²) 算力墙。DSA 引入轻量级 FP8 Lightning Indexer 动态打分，仅对 Top-K 历史 KV 块执行精确 MLA 计算，直接把长上下文推理成本压半。',
    keyNumbers: ['MLA + DSA 融合', 'Lightning Indexer', '硬件对齐块稀疏访存'],
  },
  {
    id: 'kimi-linear',
    name: 'Kimi K2 & Kimi Linear',
    family: 'Kimi',
    origin: 'CN',
    date: '2025.07 – 2025.10',
    year: 2025,
    totalParams: '1T (K2) / 48B (Linear)',
    activeParams: '32B (K2) / 3B (Linear)',
    activeRatio: '3.2% – 6.3%',
    contextLength: '128K – 1M',
    attentionType: '3:1 KDA (Kimi Delta) + MLA',
    tags: ['MLA', 'Linear / Hybrid', 'Fine-Grained MoE'],
    headline: 'K2 冲向万亿超稀疏 MoE，Kimi Linear 首证 3:1 KDA+MLA 全面超越全注意力',
    infraInsight:
      'Kimi K2 将稀疏度推至 384 选 8（约 3.2% 激活），配 MuonClip 稳定超大规模训练；Kimi Linear 则把细粒度门控 DeltaNet（KDA）与 MLA 按 3:1 交织，在 1M 上下文削减 75% KV Cache 并将 Decode 吞吐推高至 6×。',
    keyNumbers: ['3:1 KDA + MLA', 'KV 显存直降 75%', '1M 解码吞吐 6×'],
  },
  {
    id: 'mimo-v2-flash',
    name: 'Xiaomi MiMo-V2-Flash',
    family: 'Xiaomi MiMo',
    origin: 'CN',
    date: '2025.12',
    year: 2025,
    totalParams: '309B',
    activeParams: '15B',
    activeRatio: '4.9%',
    contextLength: '256K',
    attentionType: '5:1 Hybrid SWA (128t) + Global',
    tags: ['SWA Hybrid', 'Fine-Grained MoE', 'MTP'],
    headline: '极简高效的 5:1 激进混合滑动窗口 + 3 层 MTP 投机解码 + R3 路由回放',
    infraInsight:
      '教科书级推理友好架构：每 6 层仅 1 层全局注意力，其余 5 层采用仅 128-token 窗口的 SWA 配合可学习 Attention Sink，KV Cache 暴降 ~6×；3 层轻量 MTP 实现 3.6 token 平均接受长度与 2.6× 解码加速；引入 Rollout Routing Replay（R3）弥合 RL 训练与推理引擎间的 MoE 路由漂移。',
    keyNumbers: ['5:1 SWA(128t)+GA', '6× KV Cache 缩减', '3 层 MTP 2.6× 提速'],
  },
  {
    id: 'qwen35',
    name: 'Qwen3-Next / Qwen3.5',
    family: 'Qwen',
    origin: 'CN',
    date: '2025.09 – 2026.02',
    year: 2026,
    totalParams: '397B',
    activeParams: '17B',
    activeRatio: '4.3%',
    contextLength: '256K – 1M',
    attentionType: '3:1 Gated DeltaNet + Gated Full Attn',
    tags: ['Linear / Hybrid', 'Fine-Grained MoE', 'MTP'],
    headline: '全面转向 3:1 Gated DeltaNet 混合架构 + 超高稀疏 MoE',
    infraInsight:
      '75% 层采用固定状态大小的 Gated DeltaNet，每 4 层插入 1 层带输出门控的全注意力消除 Attention Sink 与异常激活；配合 Zero-Centered RMSNorm、超细粒度 4.3% 激活 MoE 与原生 MTP，大幅拉升长序列 Prefill 与并发 Decode 吞吐。',
    keyNumbers: ['3:1 GDN + 门控全注意', '397B / 17B (4.3%)', 'Zero-Centered RMSNorm'],
  },
  {
    id: 'glm-5',
    name: 'GLM-5',
    family: 'GLM',
    origin: 'CN',
    date: '2026.02',
    year: 2026,
    totalParams: '744B',
    activeParams: '40B',
    activeRatio: '5.4%',
    contextLength: '200K+',
    attentionType: 'Dynamic Sparse Attention (DSA)',
    tags: ['Sparse Attention', 'Fine-Grained MoE', 'MTP'],
    headline: '744B / 256 专家高稀疏 MoE + 动态稀疏注意力，聚焦复杂 Agent 工程',
    infraInsight:
      '将总参推至 744B 而激活严格锁在 40B，并在长程代码/Agent 上下文引入动态稀疏注意力大幅降低显存与带宽压力；后续分支还探索 Loop Transformer 递归复用中间层，以算力换参数容量。',
    keyNumbers: ['744B / 40B (256 Experts)', '动态稀疏注意力', '面向长程 Agent 推理'],
  },
  {
    id: 'mimo-v25-pro',
    name: 'Xiaomi MiMo-V2.5-Pro',
    family: 'Xiaomi MiMo',
    origin: 'CN',
    date: '2026.06',
    year: 2026,
    totalParams: '1.02T',
    activeParams: '42B',
    activeRatio: '4.1%',
    contextLength: '1M',
    attentionType: '6:1 Hybrid SWA + Global (70 Layers)',
    tags: ['SWA Hybrid', 'Fine-Grained MoE', 'MTP'],
    headline: '万亿总参仅 4.1% 激活，6:1 混合滑动窗口直冲百万原生上下文',
    infraInsight:
      '在 70 层万亿级规模下将 SWA:GA 比例进一步推高至 6:1（60 层局部 + 10 层全局），把 1M 上下文的 KV Cache 显存占用压到传统全注意力的约 1/7，在极高稀疏度下保持高推理吞吐与稳定路由。',
    keyNumbers: ['1.02T / 42B (4.1%)', '6:1 SWA+GA (70L)', '7× KV 显存压缩'],
  },
  {
    id: 'deepseek-v4',
    name: 'DeepSeek-V4',
    family: 'DeepSeek',
    origin: 'CN',
    date: '2026.05',
    year: 2026,
    totalParams: '1.6T (Pro)',
    activeParams: '49B',
    activeRatio: '3.1%',
    contextLength: '1M+',
    attentionType: 'Tiered Hybrid (SWA + CSA + HCA)',
    tags: ['MLA', 'Sparse Attention', 'Fine-Grained MoE', 'FP8', 'MTP'],
    headline: '三级混合注意力 + mHC 超连接 + Engram 条件记忆，重新定义百万上下文经济性',
    infraInsight:
      '告别全层统一注意力，组合局部窗口、带索引压缩稀疏（CSA）与极高压缩率层（HCA）；引入 mHC（流形约束超连接）稳住超深残差流，并以 Engram O(1) 条件记忆查表卸载静态知识，释放宝贵的计算与片外带宽。',
    keyNumbers: ['1.6T / 49B (3.1%)', 'CSA + HCA 分级压缩', 'mHC + Engram 查表'],
  },
  {
    id: 'hunyuan-hy4',
    name: 'Hunyuan Hy4',
    family: 'Hunyuan',
    origin: 'CN',
    date: '2026.10',
    year: 2026,
    totalParams: '770B',
    activeParams: '49B',
    activeRatio: '6.4%',
    contextLength: '1M+',
    attentionType: 'Gated DSA + IndexCache (512d)',
    tags: ['MLA', 'Sparse Attention', 'Fine-Grained MoE', 'MTP'],
    headline: 'Gated DSA + IndexCache 锚点缓存 + iHC 恒等超连接',
    infraInsight:
      '在 770B/256 专家规模下将 KV 状态压至 512 维并结合 IndexCache 复用锚点层索引，缓解百万上下文 HBM 带宽退化；配 Identity Hyper-Connections（iHC）稳定多路残差梯度与原生 MTP 翻倍解码速度。',
    keyNumbers: ['770B / 49B MoE', 'Gated DSA + IndexCache', 'iHC 多路残差稳定'],
  },
];

export interface ReferenceItem {
  title: string;
  org: string;
  year: string;
  topic: string;
}

export const TECHNICAL_REFERENCES: ReferenceItem[] = [
  {
    title: 'DeepSeek-V2 / V3 / V3.2 Technical Reports (MLA, DeepSeekMoE, FP8, DualPipe, DSA)',
    org: 'DeepSeek-AI',
    year: '2024–2026',
    topic: 'MLA · FP8 · EP · Sparse Attention',
  },
  {
    title: 'Xiaomi MiMo-V2-Flash & V2.5-Pro Technical Reports (Hybrid SWA, 3-Layer MTP, R3)',
    org: 'Xiaomi MiMo Team',
    year: '2025–2026',
    topic: 'Hybrid SWA · Speculative Decoding · RL Routing',
  },
  {
    title: 'Qwen3-Next & Qwen3.5 Architecture (3:1 Gated DeltaNet + High-Sparsity MoE)',
    org: 'Alibaba Qwen Team',
    year: '2025–2026',
    topic: 'Linear Hybrid Attention · MoE',
  },
  {
    title: 'MiniMax-01 & M1: Scaling Foundation Models with Lightning Attention',
    org: 'MiniMax',
    year: '2025',
    topic: 'Lightning Attention · Long-CoT RL',
  },
  {
    title: 'Kimi Linear: An Expressive, Efficient Attention Architecture & Kimi K2',
    org: 'Moonshot AI',
    year: '2025',
    topic: 'KDA + MLA Hybrid · Ultra-Sparse MoE',
  },
  {
    title: 'GLM-4.5 / GLM-5 & Hunyuan-Large / Hy4 Technical Reports',
    org: 'Zhipu AI · Tencent Hunyuan',
    year: '2024–2026',
    topic: 'DSA · IndexCache · Agentic MoE',
  },
  {
    title: 'How to Scale Your Model: A Systems View of LLMs on TPUs & GPUs',
    org: 'Google DeepMind (JAX-ML)',
    year: '2025',
    topic: 'Roofline · Parallelism · Systems Math',
  },
  {
    title: 'LLaMA 2/3/4, Mixtral of Experts & Gemma 2/3 Technical Reports',
    org: 'Meta · Mistral · Google',
    year: '2023–2025',
    topic: 'GQA · Coarse MoE · SWA · iRoPE Baselines',
  },
];
