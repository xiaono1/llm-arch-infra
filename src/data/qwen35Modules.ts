export type QwenModuleId =
  | 'input-norm'
  | 'gdn-stack'
  | 'gated-attn'
  | 'moe-grid'
  | 'mtp-head';

export interface Qwen35ModuleInfo {
  id: QwenModuleId;
  layerTag: string;
  name: string;
  englishName: string;
  accent: string;
  metrics: { label: string; value: string }[];
  mechanism: string;
  infraInsight: string;
}

export const QWEN35_MODULES: Qwen35ModuleInfo[] = [
  {
    id: 'gdn-stack',
    layerTag: 'LAYERS 1–3 / 4 (75%)',
    name: '3× Gated DeltaNet 线性注意力层',
    englishName: '3× Gated DeltaNet (O(1) State)',
    accent: '#6CB894',
    metrics: [
      { label: '层级占比', value: '3 : 1 (75% 层数)' },
      { label: '单层显存增长', value: 'O(1) 恒定状态' },
      { label: '状态更新', value: '门控衰减 + Delta Rule' },
    ],
    mechanism:
      '每 4 层中有 3 层用 Gated DeltaNet 取代传统 Softmax 注意力，通过固定大小的递归隐藏状态压缩历史上下文，结合门控衰减与 Delta 规则动态擦写记忆。',
    infraInsight:
      '点击工具栏切换「16K ↔ 1M」可直观看到：右侧青色 O(1) 状态块体积纹丝不动。在 256K–1M 超长上下文下彻底消除 75% 层数的 KV Cache 线性膨胀与 HBM 带宽墙。',
  },
  {
    id: 'gated-attn',
    layerTag: 'LAYER 4 / 4 (25%)',
    name: '1× 门控全注意力锚点层',
    englishName: 'Gated Full Attention (Output Gating)',
    accent: '#6B9BD2',
    metrics: [
      { label: '层级占比', value: '每 4 层插入 1 层' },
      { label: 'KV Cache', value: '仅保留 1/4 层 O(N)' },
      { label: '关键改进', value: 'Sigmoid 输出门控' },
    ],
    mechanism:
      '每经过 3 层线性状态压缩后，插入 1 层标准全注意力负责精确长程检索（Needle-in-a-Haystack），并在注意力输出端引入 Sigmoid 门控。',
    infraInsight:
      '输出门控显著抑制了 Attention Sink 与巨幅异常激活值（Massive Activations），大幅改善 FP8/低比特量化友好度，同时把全局 KV Cache 显存压到传统架构的 25%。',
  },
  {
    id: 'moe-grid',
    layerTag: 'SPARSE FFN · 4.3% ACTIVE',
    name: '超细粒度高稀疏 MoE 矩阵',
    englishName: 'High-Sparsity MoE (397B / 17B Active)',
    accent: '#D97757',
    metrics: [
      { label: '总参 / 激活参', value: '397B / 17B' },
      { label: '激活稀疏比', value: '4.3% (共享+路由)' },
      { label: '路由稳态', value: '归一化 Router 初始化' },
    ],
    mechanism:
      '由 1 个常驻共享专家（金色核心）+ 大规模细粒度路由专家阵列构成；每个 Token 仅激活极少数专家（图中暖橙高亮方块），将参数容量与单步 FLOPs 彻底解耦。',
    infraInsight:
      '95% 以上专家处于静默线框状态，单步计算量仅相当于 17B 级别；但在分布式部署时必须依赖大 EP（专家并行）与 All-to-All 通信隐藏来对抗跨卡 Dispatch 延迟。',
  },
  {
    id: 'mtp-head',
    layerTag: 'TOP · SPECULATIVE HEAD',
    name: 'MTP 多 Token 预测与投机解码头',
    englishName: 'Multi-Token Prediction (MTP)',
    accent: '#E5957A',
    metrics: [
      { label: '训练红利', value: '稠密多步监督梯度' },
      { label: '推理复用', value: '原生 Draft 投机解码' },
      { label: '系统收益', value: '拉高 Decode 算术强度' },
    ],
    mechanism:
      '在主干顶部堆叠轻量级 MTP 预测头，训练期同时预测未来多个 Token，推理期无需额外独立小模型即可直接作为 Speculative Decoding 草稿模块。',
    infraInsight:
      '针对低 Batch Decode 严重受限于权重 HBM 带宽的痛点，MTP 让单次全量权重读取并行验证多个候选 Token（t+1, t+2, t+3），直接推高 Tensor Core 有效利用率。',
  },
  {
    id: 'input-norm',
    layerTag: 'BASE · STABILITY LAYER',
    name: '输入嵌入与 Zero-Centered RMSNorm',
    englishName: 'Embedding + Zero-Centered RMSNorm',
    accent: '#A0A8B4',
    metrics: [
      { label: '核心机制', value: '零中心权重归一化' },
      { label: '目标场景', value: '混合架构 + 大规模 RL' },
      { label: '硬件意义', value: '抑制数值漂移与溢出' },
    ],
    mechanism:
      '在混合线性注意力与高稀疏 MoE 叠加的深层网络中，采用 Zero-Centered RMSNorm 防止归一化权重无界增长，保持各层激活尺度高度规整。',
    infraInsight:
      '混合架构（Linear + Full Attn）在超长上下文与强化学习（RL）阶段极易出现梯度爆炸或数值漂移；规范化底座是低精度 BF16/FP8 稳定训练与推理的前提。',
  },
];
