export interface ChainNodeInfo {
  id: string;
  title: string;
  label?: string;
  paramSubLabel?: string;
  kind: 'io' | 'embed' | 'norm' | 'gdn' | 'gqa' | 'moe' | 'add' | 'lm' | 'mtp';
  paramsB: number;
  paramsText: string;
  pos: [number, number, number];
  size: [number, number, number]; // [w(X), h(Y), d(Z)]
  color: string;
  groupId?: string;
  inShape: string;
  outShape: string;
  summary: string;
  /** 1-indexed inclusive [startLine, endLine] in QWEN35_PYTORCH_CODE where this module is defined */
  codeRange: [number, number];
}

export interface ChainEdgeInfo {
  from: string;
  to: string;
  kind: 'data' | 'residual' | 'reuse';
  arcOutX?: number;
}

export interface ChainGroupInfo {
  id: string;
  title: string;
  paramBadge: string;
  color: string;
  minY: number;
  maxY: number;
}

export interface OuterRepeatBracket {
  title: string;
  sub: string;
  minY: number;
  maxY: number;
}

/**
 * Read-only PyTorch module definitions for Qwen3.5-397B-A17B
 * Line numbers (1-indexed) are referenced by every 3D node's `codeRange`.
 */
export const QWEN35_PYTORCH_CODE: string[] = [
  '# modeling_qwen3_5_moe.py  (Read-only · Qwen3.5-397B-A17B)',
  'import torch',
  'import torch.nn as nn',
  'import torch.nn.functional as F',
  '',
  'class ZeroCenteredRMSNorm(nn.Module):',
  '    def __init__(self, dim: int = 4096, eps: float = 1e-6):',
  '        super().__init__()',
  '        # Zero-centered weight prevents drift in hybrid + RL training',
  '        self.weight = nn.Parameter(torch.zeros(dim))',
  '        self.eps = eps',
  '    def forward(self, x):  # [B, S, 4096] -> [B, S, 4096]',
  '        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)',
  '        return norm * (1.0 + self.weight)',
  '',
  'class GatedDeltaNet(nn.Module):  # 45/60 layers (3 of every 4)',
  '    def __init__(self, d_model=4096, n_heads=64, head_dim=128):',
  '        super().__init__()',
  '        self.qkv_ab = nn.Linear(d_model, n_heads * head_dim * 3 + n_heads * 2)',
  '        self.out_gate = nn.Linear(d_model, n_heads * head_dim)',
  '        self.o_proj = nn.Linear(n_heads * head_dim, d_model)',
  '    def forward(self, x, S_prev):',
  '        # O(1) constant state: S_t shape = [B, 64, 128, 128]',
  '        q, k, v, alpha, beta = self.split_qkv_ab(self.qkv_ab(x))',
  '        S_t = alpha * S_prev + beta * outer(k, v - matmul(S_prev, k))',
  '        y = matmul(q, S_t) * torch.sigmoid(self.out_gate(x))',
  '        return self.o_proj(y), S_t',
  '',
  'class GatedGQA(nn.Module):  # 15/60 layers (1 of every 4 · 16:1 GQA)',
  '    def __init__(self, d_model=4096, n_q=32, n_kv=2, head_dim=256):',
  '        super().__init__()',
  '        self.q_gate = nn.Linear(d_model, n_q * head_dim * 2)',
  '        self.k_proj = nn.Linear(d_model, n_kv * head_dim)   # 2 KV heads',
  '        self.v_proj = nn.Linear(d_model, n_kv * head_dim)',
  '        self.o_proj = nn.Linear(n_q * head_dim, d_model)',
  '    def forward(self, x, kv_cache):',
  '        # KV Cache shape = [B, 2, S, 256] (O(N), only 15 layers total)',
  '        q, gate = self.q_gate(x).chunk(2, dim=-1)',
  '        k, v = kv_cache.update(self.k_proj(x), self.v_proj(x))',
  '        attn = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)',
  '        return self.o_proj(attn * torch.sigmoid(gate))  # suppress outliers',
  '',
  'class SparseMoE512(nn.Module):  # All 60 layers · 6.45B / 0.14B active',
  '    def __init__(self, d_model=4096, d_ff=1024, n_experts=512, top_k=10):',
  '        super().__init__()',
  '        self.router = nn.Linear(d_model, n_experts, bias=False)',
  '        self.experts = nn.ModuleList([SwiGLU(d_model, d_ff) for _ in range(n_experts)])',
  '        self.shared_expert = SwiGLU(d_model, d_ff)',
  '    def forward(self, x):  # [B, S, 4096] -> Top-10 EP dispatch -> [B, S, 4096]',
  '        weights, indices = torch.topk(F.softmax(self.router(x), -1), k=10)',
  '        routed = ep_all_to_all_dispatch_combine(x, self.experts, indices, weights)',
  '        return routed + self.shared_expert(x)',
  '',
  'class MTPModule(nn.Module):  # Speculative draft head reusing LM Head',
  '    def __init__(self, d_model=4096):',
  '        super().__init__()',
  '        self.proj = nn.Linear(d_model * 2, d_model)  # 8192 -> 4096',
  '        self.decoder_layer = LightweightBlock(d_model)',
  '    def forward(self, h_t, next_emb, shared_lm_head):',
  '        x = self.proj(torch.cat([h_t, next_emb], dim=-1))  # [B, 1, 8192]',
  '        return shared_lm_head(self.decoder_layer(x))       # -> x_{t+2}',
  '',
  'class Qwen35ForCausalLM(nn.Module):  # 397B total / 17B active (4.3%)',
  '    def __init__(self, vocab_size=248320, d_model=4096):',
  '        super().__init__()',
  '        self.embed_tokens = nn.Embedding(vocab_size, d_model)  # 1.02B',
  '        # 3:1 repeating pattern × 15 = 60 layers (45 GDN + 15 GQA)',
  '        self.layers = nn.ModuleList([',
  '            Layer(GatedGQA() if (i + 1) % 4 == 0 else GatedDeltaNet(), SparseMoE512())',
  '            for i in range(60)',
  '        ])',
  '        self.final_norm = ZeroCenteredRMSNorm(d_model)',
  '        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)  # 1.02B',
  '        self.mtp = MTPModule(d_model)',
  '    def forward(self, input_ids):  # Input: [B, S] -> Output: [B, S, 248320]',
  '        x = self.embed_tokens(input_ids)',
  '        for layer in self.layers:',
  '            x = x + layer.mixer(layer.norm1(x))  # Residual Add (+)',
  '            x = x + layer.moe(layer.norm2(x))    # Residual Add (+)',
  '        h_t = self.final_norm(x)',
  '        return self.lm_head(h_t)',
];

// True 3D volume proportionality: V = w * h * d ∝ P (edge ∝ P^(1/3))
function sizeFromParamsB(paramsB: number): [number, number, number] {
  const s = Math.cbrt(Math.max(paramsB, 0.001));
  return [
    Number((2.15 * s).toFixed(2)),
    Number((0.54 * s).toFixed(2)),
    Number((1.28 * s).toFixed(2)),
  ];
}

// Clean balanced architectural sizes (default sleek mode)
const BALANCED_SIZE: Record<ChainNodeInfo['kind'], [number, number, number]> = {
  io: [1.55, 0.24, 0.85],
  embed: [2.05, 0.46, 1.05],
  norm: [1.55, 0.08, 0.85],
  gdn: [2.05, 0.48, 1.06],
  gqa: [2.15, 0.52, 1.1],
  moe: [2.1, 0.48, 1.06],
  add: [0.22, 0.22, 0.22],
  lm: [2.05, 0.48, 1.06],
  mtp: [1.45, 0.44, 0.92],
};

export function buildQwen35VerticalChain(scaleByParams: boolean): {
  nodes: ChainNodeInfo[];
  edges: ChainEdgeInfo[];
  groups: ChainGroupInfo[];
  outerRepeat: OuterRepeatBracket;
} {
  const nodes: ChainNodeInfo[] = [];
  const edges: ChainEdgeInfo[] = [];
  const groups: ChainGroupInfo[] = [];

  const getSize = (kind: ChainNodeInfo['kind'], paramsB: number): [number, number, number] => {
    if (!scaleByParams) return BALANCED_SIZE[kind];
    if (kind === 'io' || kind === 'add') return BALANCED_SIZE[kind];
    if (kind === 'norm') return [0.9, 0.06, 0.52];
    return sizeFromParamsB(paramsB);
  };

  let cursorY = 12.0;
  const pushNode = (
    spec: Omit<ChainNodeInfo, 'pos'>,
    gapBefore = 0.52
  ): ChainNodeInfo => {
    const h = spec.size[1];
    if (nodes.length > 0) {
      cursorY -= gapBefore + h / 2;
    } else {
      cursorY -= h / 2;
    }
    const node: ChainNodeInfo = {
      ...spec,
      pos: [0, Number(cursorY.toFixed(2)), 0],
    };
    cursorY -= h / 2;
    nodes.push(node);
    return node;
  };

  // 1. TOP: Input & Embedding
  const inputNode = pushNode({
    id: 'input',
    title: '输入 Token IDs',
    label: 'Input',
    paramSubLabel: '[B, S]',
    kind: 'io',
    paramsB: 0,
    paramsText: '0',
    size: getSize('io', 0),
    color: '#7DD3FC',
    inShape: '[B, S]',
    outShape: '[B, S]',
    summary: '离散输入序列（248,320 大词表提升中文与代码压缩率，有效缩短上下文长度 S）。',
    codeRange: [75, 76],
  }, 0);

  const embNode = pushNode({
    id: 'embed',
    title: 'Token Embedding',
    label: 'Embed',
    paramSubLabel: '1.02B',
    kind: 'embed',
    paramsB: 1.02,
    paramsText: '1.02B',
    size: getSize('embed', 1.02),
    color: '#E879A9',
    inShape: '[B, S]',
    outShape: '[B, S, 4096]',
    summary: '词嵌入矩阵 [248320 × 4096]（1.02B 参数），将输入映射到 4,096 维主干残差流。',
    codeRange: [64, 66],
  }, 0.56);
  edges.push({ from: inputNode.id, to: embNode.id, kind: 'data' });

  let prevId = embNode.id;

  // 2. REPEATING 3:1 UNIT (×15 = 60 Layers): L1 GDN -> L2 GDN -> L3 GDN -> L4 GQA
  const outerTopY = cursorY - 0.36;
  const blockDefs = [
    { prefix: 'b0', layer: 'L1', isGqa: false, title: 'L1 · GDN', paramBadge: '6.52B' },
    { prefix: 'b1', layer: 'L2', isGqa: false, title: 'L2 · GDN', paramBadge: '6.52B' },
    { prefix: 'b2', layer: 'L3', isGqa: false, title: 'L3 · GDN', paramBadge: '6.52B' },
    { prefix: 'b3', layer: 'L4', isGqa: true, title: 'L4 · GQA', paramBadge: '6.56B' },
  ];

  blockDefs.forEach((b) => {
    const groupTopY = cursorY - 0.44;
    const mixParamsB = b.isGqa ? 0.11 : 0.07;
    const mixColor = b.isGqa ? '#7EA8E8' : '#52C79A';
    const mixKind = b.isGqa ? 'gqa' : 'gdn';

    // Generous inter-layer gap so main-chain downward data balls are clearly visible!
    const n1 = pushNode({
      id: `${b.prefix}-n1`,
      title: `${b.layer} · Zero-Centered RMSNorm`,
      kind: 'norm',
      paramsB: 0.000004,
      paramsText: '4K',
      size: getSize('norm', 0.000004),
      color: '#5EEAD4',
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: '零中心归一化，抑制深层混合架构与 RL 阶段权重漂移。',
      codeRange: [6, 14],
    }, 0.72);
    edges.push({ from: prevId, to: n1.id, kind: 'data' });

    const mix = pushNode({
      id: `${b.prefix}-mix`,
      title: b.isGqa
        ? `${b.layer} · Gated GQA (32Q:2KV · 16:1)`
        : `${b.layer} · Gated DeltaNet (GDN 线性注意力)`,
      label: b.isGqa ? 'GQA' : 'GDN',
      paramSubLabel: b.isGqa ? '0.11B' : '0.07B',
      kind: mixKind,
      paramsB: mixParamsB,
      paramsText: b.isGqa ? '0.11B' : '0.07B',
      size: getSize(mixKind, mixParamsB),
      color: mixColor,
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: b.isGqa
        ? '[B, S, 4096] · KV[B, 2, S, 256]'
        : '[B, S, 4096] · Sₜ[B, 64, 128²]',
      summary: b.isGqa
        ? '每 4 层占 1 层（全网共 15 层）：32Q:2KV 极致 16:1 GQA + Sigmoid 输出门控消除 Attention Sink。'
        : '每 4 层占 3 层（全网共 45 层）：维护 O(1) 恒定大小递归状态 [B, 64, 128, 128]，不随上下文长度膨胀。',
      codeRange: b.isGqa ? [29, 41] : [16, 27],
    }, 0.44);
    edges.push({ from: n1.id, to: mix.id, kind: 'data' });

    const a1 = pushNode({
      id: `${b.prefix}-a1`,
      title: `${b.layer} · Residual Add (+)`,
      kind: 'add',
      paramsB: 0,
      paramsText: '0',
      size: getSize('add', 0),
      color: '#CBD5E1',
      groupId: b.prefix,
      inShape: '2 × [B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: 'x ← x + Mixer(RMSNorm(x)) 残差汇合点。',
      codeRange: [77, 79],
    }, 0.42);
    edges.push({ from: mix.id, to: a1.id, kind: 'data' });
    edges.push({
      from: n1.id,
      to: a1.id,
      kind: 'residual',
      arcOutX: scaleByParams ? 1.55 : 1.85,
    });

    const n2 = pushNode({
      id: `${b.prefix}-n2`,
      title: `${b.layer} · Pre-MoE RMSNorm`,
      kind: 'norm',
      paramsB: 0.000004,
      paramsText: '4K',
      size: getSize('norm', 0.000004),
      color: '#5EEAD4',
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: '稀疏 MoE 前馈入口归一化。',
      codeRange: [6, 14],
    }, 0.42);
    edges.push({ from: a1.id, to: n2.id, kind: 'data' });

    const moe = pushNode({
      id: `${b.prefix}-moe`,
      title: `${b.layer} · Sparse MoE (512 专家 · Top-10+1)`,
      label: 'MoE',
      paramSubLabel: '6.45B',
      kind: 'moe',
      paramsB: 6.45,
      paramsText: '6.45B (0.14B active)',
      size: getSize('moe', 6.45),
      color: '#E38C5C',
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096] (Top-10+1)',
      summary:
        '每层 512 路由专家（Top-10 激活）+ 1 共享专家，单层 6.45B 总参而仅激活 0.14B；开启「参数比例」可直观看出 MoE 占据全网 97%+ 权重。',
      codeRange: [43, 52],
    }, 0.44);
    edges.push({ from: n2.id, to: moe.id, kind: 'data' });

    const a2 = pushNode({
      id: `${b.prefix}-a2`,
      title: `${b.layer} · MoE Residual Add (+)`,
      kind: 'add',
      paramsB: 0,
      paramsText: '0',
      size: getSize('add', 0),
      color: '#CBD5E1',
      groupId: b.prefix,
      inShape: '2 × [B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: 'x ← x + MoE(RMSNorm(x))，输出向下流入下一层。',
      codeRange: [77, 79],
    }, 0.42);
    edges.push({ from: moe.id, to: a2.id, kind: 'data' });
    edges.push({
      from: n2.id,
      to: a2.id,
      kind: 'residual',
      arcOutX: scaleByParams ? 2.85 : 1.95,
    });

    groups.push({
      id: b.prefix,
      title: b.title,
      paramBadge: b.paramBadge,
      color: mixColor,
      maxY: groupTopY,
      minY: cursorY - 0.18,
    });

    prevId = a2.id;
  });

  const outerRepeat: OuterRepeatBracket = {
    title: '3:1 重复 × 15 次',
    sub: '共 60 层 (45 GDN + 15 GQA)',
    maxY: outerTopY,
    minY: cursorY - 0.3,
  };

  // 3. BOTTOM: Final RMSNorm -> LM Head -> Output (+ MTP Side Branch)
  const finalNorm = pushNode({
    id: 'final-norm',
    title: 'Final Zero-Centered RMSNorm',
    kind: 'norm',
    paramsB: 0.000004,
    paramsText: '4K',
    size: getSize('norm', 0.000004),
    color: '#5EEAD4',
    inShape: '[B, S, 4096]',
    outShape: 'hₜ: [B, S, 4096]',
    summary: '第 60 层末端归一化，输出 hₜ 同时送给下方 LM Head 与右侧 MTP 投机分支。',
    codeRange: [72, 72],
  }, 0.78);
  edges.push({ from: prevId, to: finalNorm.id, kind: 'data' });

  const lmHead = pushNode({
    id: 'lm-head',
    title: 'LM Head (Vocab Classifier)',
    label: 'LM Head',
    paramSubLabel: '1.02B',
    kind: 'lm',
    paramsB: 1.02,
    paramsText: '1.02B',
    size: getSize('lm', 1.02),
    color: '#E8B866',
    inShape: '[B, S, 4096]',
    outShape: '[B, S, 248320]',
    summary: '线性分类头 [4096 × 248320]（1.02B 参数），同时被右侧 MTP 分支复用权重。',
    codeRange: [73, 73],
  }, 0.56);
  edges.push({ from: finalNorm.id, to: lmHead.id, kind: 'data' });

  const outNode = pushNode({
    id: 'output',
    title: 'Output Logits (xₜ₊₁)',
    label: 'Output',
    paramSubLabel: '[B, S, 248320]',
    kind: 'io',
    paramsB: 0,
    paramsText: '0',
    size: getSize('io', 0),
    color: '#7DD3FC',
    inShape: '[B, S, 248320]',
    outShape: '[B, S, 248320]',
    summary: '采样生成主干下一 Token xₜ₊₁。',
    codeRange: [80, 81],
  }, 0.56);
  edges.push({ from: lmHead.id, to: outNode.id, kind: 'data' });

  // MTP Branch cleanly on the right of LM Head
  const mtpSize = getSize('mtp', 0.55);
  const mtpNode: ChainNodeInfo = {
    id: 'mtp',
    title: 'MTP 投机解码分支 (复用 LM Head)',
    label: 'MTP',
    paramSubLabel: '~0.55B',
    kind: 'mtp',
    paramsB: 0.55,
    paramsText: '~0.55B',
    pos: [scaleByParams ? 3.25 : 2.95, lmHead.pos[1], 0],
    size: mtpSize,
    color: '#D97757',
    inShape: 'Concat[hₜ, Emb(xₜ₊₁)] [B,1,8192]',
    outShape: '[B, 1, 4096] → Shared LM Head',
    summary: '拼接 hₜ 与 xₜ₊₁ 嵌入（8192→4096）经单层轻量块后，沿金色虚线复用 LM Head 并行预测 xₜ₊₂。',
    codeRange: [54, 61],
  };
  nodes.push(mtpNode);
  edges.push({ from: finalNorm.id, to: mtpNode.id, kind: 'data' });
  edges.push({ from: mtpNode.id, to: lmHead.id, kind: 'reuse' });

  return { nodes, edges, groups, outerRepeat };
}

export const QWEN35_CHAIN_NODES = buildQwen35VerticalChain(false).nodes;

export const TENSOR_JOURNEY = [
  { nodeId: 'input', label: 'B×S', color: '#7DD3FC' },
  { nodeId: 'embed', label: 'Embed · 4096', color: '#E879A9' },
  { nodeId: 'b0-mix', label: '3× GDN Sₜ[64×128²]', color: '#52C79A' },
  { nodeId: 'b0-moe', label: 'MoE 512E→4096', color: '#E38C5C' },
  { nodeId: 'b3-mix', label: '1× GQA KV[2×S×256]', color: '#7EA8E8' },
  { nodeId: 'lm-head', label: 'LM Head · 248320', color: '#E8B866' },
  { nodeId: 'mtp', label: 'MTP 8192→4096', color: '#D97757' },
];
