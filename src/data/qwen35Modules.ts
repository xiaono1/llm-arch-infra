export type QwenStageId =
  | 'embedding'
  | 'macro-60l'
  | 'gdn-block'
  | 'gated-attn-block'
  | 'moe-ffn'
  | 'lm-head'
  | 'mtp-branch';

export interface TensorStep {
  op: string;
  shape: string;
  note: string;
}

export interface Qwen35StageInfo {
  id: QwenStageId;
  stepNum: string;
  layerTag: string;
  name: string;
  accent: string;
  flowShape: string; // Floating shape badge shown in 3D next to active tensor packet
  configSpecs: { label: string; value: string }[];
  tensorPipeline: TensorStep[];
  infraInsight: string;
}

/**
 * Verified architectural dimensions from Qwen/Qwen3.5-397B-A17B config.json:
 * - hidden_size: 4096
 * - num_hidden_layers: 60 = 15 × [3× (Gated DeltaNet + MoE) + 1× (Gated Full Attn + MoE)]
 * - Gated DeltaNet (45 layers): linear_num_value_heads=64, linear_key_head_dim=128
 * - Gated Full Attn (15 layers): num_attention_heads=32, num_key_value_heads=2 (16:1 GQA), head_dim=256
 * - MoE (all 60 layers): 512 routed experts (Top-10 active) + 1 shared expert, moe_intermediate_size=1024
 * - vocab_size: 248,320
 */
export const QWEN35_STAGES: Qwen35StageInfo[] = [
  {
    id: 'embedding',
    stepNum: '01',
    layerTag: 'TOP · INPUT EMBEDDING',
    name: '输入分词与 Embedding',
    accent: '#A0A8B4',
    flowShape: 'x₀: [B, S, 4096]',
    configSpecs: [
      { label: '词表大小 V', value: '248,320' },
      { label: '隐藏维度 d', value: '4,096' },
      { label: '归一化方式', value: 'Zero-Centered RMSNorm' },
    ],
    tensorPipeline: [
      { op: 'Token IDs', shape: '[B, S]', note: 'Batch × SeqLen 离散输入' },
      { op: 'Embed Lookup', shape: '[248320, 4096]', note: '词嵌入查表（~1.02B 权重）' },
      { op: 'Hidden State x₀', shape: '[B, S, 4096]', note: '向下流入 60 层主干残差流' },
    ],
    infraInsight:
      'Qwen3.5 采用 248K 大词表提升中文与代码压缩率，减少长上下文 Token 数；主干全部采用 Zero-Centered RMSNorm 防止混合架构与大规模 RL 下的权重漂移。',
  },
  {
    id: 'macro-60l',
    stepNum: '02',
    layerTag: 'BACKBONE · 60 LAYERS = 15 × (3:1)',
    name: '60 层主干：15 组 (3:1) 重复宏块',
    accent: '#6CB894',
    flowShape: '15× Block · [B, S, 4096]',
    configSpecs: [
      { label: '总层数 L', value: '60 层 (15×4)' },
      { label: 'GDN 线性层', value: '45 层 (75%)' },
      { label: '门控全注意层', value: '15 层 (25%)' },
    ],
    tensorPipeline: [
      { op: 'Macro-Block ×15', shape: 'L1..L60', note: '左侧 3D 纵列真实展示全部 60 层条带' },
      { op: '每组前 3 层', shape: '3× (GDN + MoE)', note: 'L1–L3：线性注意力 + 512 专家 MoE' },
      { op: '每组第 4 层', shape: '1× (Attn + MoE)', note: 'L4：门控全注意力 + 512 专家 MoE' },
    ],
    infraInsight:
      '每一层（无论 GDN 还是全注意）都成对配有一个完整 MoE FFN 子层与残差连接。将 75% 的 Token Mixer 替换为线性状态后，整网 262K–1M 推理的 KV Cache 显存骤降。',
  },
  {
    id: 'gdn-block',
    stepNum: '03',
    layerTag: 'LAYERS L1–L3 · LINEAR MIXER (45/60)',
    name: 'L1–L3：Gated DeltaNet 线性注意力',
    accent: '#6CB894',
    flowShape: 'Sₜ: [B, 64, 128, 128] (O(1))',
    configSpecs: [
      { label: 'Value Heads', value: '64 Heads' },
      { label: 'Head Dim', value: '128' },
      { label: '每层状态显存', value: 'O(1) 恒定大小' },
    ],
    tensorPipeline: [
      { op: 'Input x', shape: '[B, S, 4096]', note: '经 Zero-Centered RMSNorm 输入' },
      { op: 'Q, K, V, α, β', shape: '[B, S, 64, 128]', note: '线性投影 + 门控衰减 α 与写率 β' },
      { op: 'Delta State Sₜ', shape: '[B, 64, 128, 128]', note: '固定状态矩阵（16K→1M 体积不变！）' },
      { op: 'Residual Out', shape: '[B, S, 4096]', note: '输出门控 + 残差相加后进入本层 MoE' },
    ],
    infraInsight:
      '每个序列每层仅维护固定 [64, 128, 128] 递归状态（BF16 仅 ~2MB/层），与上下文长度 S 完全解耦；点击「16K ↔ 1M」可对比右侧青色固定方块与 L4 蓝色 KV 平面的巨大差异。',
  },
  {
    id: 'gated-attn-block',
    stepNum: '04',
    layerTag: 'LAYER L4 · ANCHOR FULL ATTN (15/60)',
    name: 'L4：门控全注意力（16:1 极致 GQA）',
    accent: '#6B9BD2',
    flowShape: 'KV: [B, 2, S, 256] (O(N))',
    configSpecs: [
      { label: 'Q / KV Heads', value: '32 Q : 2 KV (16:1)' },
      { label: 'Head Dim', value: '256' },
      { label: '输出门控', value: 'Sigmoid Output Gate' },
    ],
    tensorPipeline: [
      { op: 'Q & Gate Proj', shape: '[B, S, 32, 256]', note: '32 查询头 + 逐元素 Sigmoid 输出门' },
      { op: 'K, V Cache', shape: '[B, 2, S, 256]', note: '仅 2 个 KV Head！仍随长度 S 线性增长' },
      { op: 'Gated SDPA', shape: '[B, S, 32, 256]', note: 'σ(Gate) ⊙ Attn(Q,K,V) 抑制异常激活' },
      { op: 'O Proj + Res', shape: '[B, S, 4096]', note: '投影回 4096 维并流入 L4 MoE 子层' },
    ],
    infraInsight:
      '全网仅 15 层需要存 KV Cache，且单层采用极致的 32Q:2KV（16:1 GQA），叠加输出门控消除 Attention Sink 与 Outlier，使 1M 上下文在单机集群内依然具备极高并发。',
  },
  {
    id: 'moe-ffn',
    stepNum: '05',
    layerTag: 'ALL 60 LAYERS · PAIRED SPARSE FFN',
    name: '每层配对：512 专家细粒度 MoE FFN',
    accent: '#D97757',
    flowShape: 'Top-10+1 · d_ff=1024 → [B, S, 4096]',
    configSpecs: [
      { label: '路由专家总数', value: '512 Experts' },
      { label: '每 Token 激活', value: '10 路由 + 1 共享' },
      { label: '专家中间维', value: 'd_ff = 1,024' },
    ],
    tensorPipeline: [
      { op: 'Router Gate', shape: '[B, S, 512]', note: '计算 512 个专家亲和度并取 Top-10' },
      { op: 'All-to-All Dispatch', shape: '[Tₑ, 4096]', note: '将 Token 分发到对应 EP 显卡专家' },
      { op: 'SwiGLU Expert', shape: '[Tₑ, 1024] → [Tₑ, 4096]', note: '10 路由专家 + 1 共享专家并行计算' },
      { op: 'Combine + Res', shape: '[B, S, 4096]', note: '加权聚合回主残差流，向下传递至下一层' },
    ],
    infraInsight:
      '总参 397B 绝大部分分布在 60 × 512 个细粒度专家中，单 Token 仅激活 17B（4.3%）；推理系统通过大规模 EP 与双微批次 Overlap 隐藏跨卡 Dispatch/Combine 通信。',
  },
  {
    id: 'lm-head',
    stepNum: '06',
    layerTag: 'BOTTOM · MAIN OUTPUT HEAD',
    name: '最终输出：RMSNorm + LM Head',
    accent: '#DFB06E',
    flowShape: 'Logits: [B, S, 248320]',
    configSpecs: [
      { label: '输入隐状态 hₜ', value: '[B, S, 4096]' },
      { label: '投影权重矩阵', value: '[4096, 248320]' },
      { label: '输出预测', value: 'P(xₜ₊₁)' },
    ],
    tensorPipeline: [
      { op: 'Final RMSNorm', shape: '[B, S, 4096]', note: '第 60 层输出隐状态 hₜ 归一化' },
      { op: 'LM Head Linear', shape: '[4096, 248320]', note: '映射到完整 248,320 维词表空间' },
      { op: 'Next Token xₜ₊₁', shape: '[B, S, 248320]', note: '采样生成主干预测 Token xₜ₊₁' },
    ],
    infraInsight:
      '由于词表高达 248K，LM Head 矩阵乘本身占 ~1B 参数；通常在张量并行（TP）下沿词表维切分（Vocab Parallel）避免单卡显存峰值。',
  },
  {
    id: 'mtp-branch',
    stepNum: '07',
    layerTag: 'BOTTOM BRANCH · SPECULATIVE DECODING',
    name: 'MTP 多 Token 预测分支（复用 LM Head）',
    accent: '#E5957A',
    flowShape: 'Concat[B,1,8192] → Proj[4096] → xₜ₊₂',
    configSpecs: [
      { label: '融合输入拼接', value: '[hₜ ∥ Emb(xₜ₊₁)] = 8192' },
      { label: '线性降维投影', value: 'W_proj: 8192 → 4096' },
      { label: '输出头复用', value: '共享主干 LM Head' },
    ],
    tensorPipeline: [
      { op: 'Concat 拼接', shape: '[B, 1, 8192]', note: '拼接主干隐状态 hₜ 与 xₜ₊₁ 的 Embedding' },
      { op: 'Linear Proj', shape: '[8192 → 4096]', note: '线性投影融合回主干维度 [B, 1, 4096]' },
      { op: 'MTP Decoder', shape: '[B, 1, 4096]', note: '经过 1 层轻量 Transformer 块提取特征' },
      { op: 'Shared LM Head', shape: '[B, 1, 248320]', note: '复用主干 LM Head 输出投机草稿 xₜ₊₂' },
    ],
    infraInsight:
      'MTP 不是漂浮的装饰块，而是真实的拼接→降维→轻量层→共享 LM Head 旁路！推理时一次全模型权重读取即可并行验证多步草稿，把 Decode 推向算力屋顶。',
  },
];
