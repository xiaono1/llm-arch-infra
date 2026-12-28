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
  /** 1-indexed inclusive [startLine, endLine] in QWEN35_PYTORCH_CODE */
  codeRange: [number, number];
  /** Official upstream line anchor in huggingface/transformers */
  upstreamLine: number;
}

export interface ChainEdgeInfo {
  from: string;
  to: string;
  kind: 'data' | 'residual' | 'reuse' | 'optional' | 'chain';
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

export const TRANSFORMERS_SOURCE_URL =
  'https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py';

/**
 * Verbatim official excerpts from huggingface/transformers:
 * src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
 */
const RAW_TRANSFORMERS_CODE = `# Source: huggingface/transformers
# Path:   src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py

# --- L1011: Zero-Centered RMSNorm ---
@use_kernel_forward_from_hub("RMSNormZeroCentered")
class Qwen3_5MoeRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        hidden_states = hidden_states * (1.0 + self.weight.float())
        return hidden_states.to(input_dtype)

# --- L568: Gated DeltaNet (Linear Attention, 45/60 layers) ---
class Qwen3_5MoeGatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim, out_channels=self.conv_dim,
            bias=False, kernel_size=config.linear_conv_kernel_dim,
            groups=self.conv_dim, padding=config.linear_conv_kernel_dim - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.norm = Qwen3_5MoeRMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(self, hidden_states: torch.Tensor, cache: Cache | None = None, ...):
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b, a = self.in_proj_b(hidden_states), self.in_proj_a(hidden_states)
        mixed_qkv = causal_conv1d_forward(self.conv1d, mixed_qkv, cache, self.layer_idx, ...)
        query, key, value = torch.split(mixed_qkv.transpose(1, 2), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        # Decode (seq_len == 1): torch_recurrent_gated_delta_rule; Prefill: torch_chunk_gated_delta_rule
        core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=recurrent_state, ...
        )
        if cache is not None:
            cache.update_recurrent_state(last_recurrent_state, self.layer_idx)
        core_attn_out = self.norm(core_attn_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(core_attn_out.reshape(batch_size, seq_len, -1))

# --- L834: Gated GQA Attention (Full Attention, 15/60 layers) ---
class Qwen3_5MoeAttention(nn.Module):
    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int):
        super().__init__()
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, position_embeddings, attention_mask, cache=None, **kwargs):
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
        attn_output, attn_weights = attention_interface(self, query_states, key_states, value_states, attention_mask, ...)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output), attn_weights

# --- L929–L1008: Sparse MoE Block (512 Experts + Gated Shared Expert) ---
@use_experts_implementation
class Qwen3_5MoeExperts(nn.Module):
    """Collection of expert weights stored as 3D tensors."""
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

@use_kernel_forward_from_hub("SoftmaxTopKRouter")
class Qwen3_5MoeTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

class Qwen3_5MoeSparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = Qwen3_5MoeTopKRouter(config)
        self.experts = Qwen3_5MoeExperts(config)
        self.shared_expert = Qwen3_5MoeMLP(config, intermediate_size=config.shared_expert_intermediate_size)
        self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.view(-1, hidden_dim)
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        _, routing_weights, selected_experts = self.gate(hidden_states_reshaped)
        expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)
        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states_reshaped)) * shared_expert_output
        expert_output = expert_output + shared_expert_output
        return expert_output.reshape(batch_size, sequence_length, hidden_dim)

# --- L1031: Decoder Layer (3:1 linear_attention / full_attention + MoE) ---
class Qwen3_5MoeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3_5MoeTextConfig, layer_idx: int):
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5MoeGatedDeltaNet(config, layer_idx)
        elif self.block_type == "full_attention":
            self.self_attn = Qwen3_5MoeAttention(config, layer_idx)
        self.mlp = Qwen3_5MoeSparseMoeBlock(config)
        self.input_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, ...):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states=hidden_states, cache=cache, ...)
        elif self.block_type == "full_attention":
            hidden_states, _ = self.self_attn(hidden_states=hidden_states, cache=cache, ...)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states

# --- L1387: Text Model Backbone (Embedding + 60 Layers + Final Norm) ---
class Qwen3_5MoeTextModel(Qwen3_5MoePreTrainedModel):
    def __init__(self, config: Qwen3_5MoeTextConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen3_5MoeDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config=config)

# --- L1911: CausalLM Head & MTP Checkpoint Note ---
class Qwen3_5MoeForCausalLM(Qwen3_5MoePreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    # Note: HF transformers skips mtp.* weights by default (executed in vLLM/SGLang for speculative decoding)
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]

    def __init__(self, config: Qwen3_5MoeTextConfig):
        super().__init__(config)
        self.model = Qwen3_5MoeTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok

    def forward(self, input_ids: torch.LongTensor | None = None, ...):
        outputs = self.model(input_ids=input_ids, ...)
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)
        return MoeCausalLMOutputWithPast(logits=logits, cache=outputs.cache, ...)`;

export const QWEN35_PYTORCH_CODE: string[] = RAW_TRANSFORMERS_CODE.split('\n');

function findRange(startSubstr: string, endSubstr: string): [number, number] {
  const sIdx = QWEN35_PYTORCH_CODE.findIndex((l) => l.includes(startSubstr));
  if (sIdx < 0) return [1, 1];
  const eIdx = QWEN35_PYTORCH_CODE.findIndex(
    (l, i) => i >= sIdx && l.includes(endSubstr)
  );
  return [sIdx + 1, eIdx >= 0 ? eIdx + 1 : sIdx + 1];
}

const RANGES = {
  norm: findRange('class Qwen3_5MoeRMSNorm', 'return hidden_states.to(input_dtype)'),
  gdn: findRange('class Qwen3_5MoeGatedDeltaNet', 'return self.out_proj(core_attn_out'),
  gqa: findRange('class Qwen3_5MoeAttention', 'return self.o_proj(attn_output)'),
  moe: findRange('class Qwen3_5MoeSparseMoeBlock', 'return expert_output.reshape'),
  residual: findRange('hidden_states = residual + hidden_states', 'return residual + hidden_states'),
  embed: findRange('self.embed_tokens = nn.Embedding', 'self.embed_tokens = nn.Embedding'),
  input: findRange('def forward(self, input_ids:', 'outputs = self.model(input_ids=input_ids'),
  finalNorm: findRange('self.norm = Qwen3_5MoeRMSNorm', 'self.norm = Qwen3_5MoeRMSNorm'),
  lmHead: findRange('self.lm_head = nn.Linear', 'self.lm_head = nn.Linear'),
  output: findRange('logits = self.lm_head(hidden_states)', 'return MoeCausalLMOutputWithPast'),
  mtp: findRange('# Note: HF transformers skips mtp.*', '_keys_to_ignore_on_load_unexpected'),
};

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
  moe: [2.48, 0.58, 1.24],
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
    codeRange: RANGES.input,
    upstreamLine: 1933,
  }, 0);

  const embNode = pushNode({
    id: 'embed',
    title: 'Token Embedding (self.embed_tokens)',
    label: 'Embed',
    paramSubLabel: '1.02B',
    kind: 'embed',
    paramsB: 1.02,
    paramsText: '1.02B',
    size: getSize('embed', 1.02),
    color: '#E879A9',
    inShape: '[B, S]',
    outShape: '[B, S, 4096]',
    summary: '词嵌入矩阵 [248320 × 4096]（1.02B 参数），在 Qwen3_5MoeTextModel 中定义。',
    codeRange: RANGES.embed,
    upstreamLine: 1392,
  }, 0.56);
  edges.push({ from: inputNode.id, to: embNode.id, kind: 'data' });

  let prevId = embNode.id;

  // 2. REPEATING 3:1 UNIT (×15 = 60 Layers): L1 GDN -> L2 GDN -> L3 GDN -> L4 GQA
  const outerTopY = cursorY - 0.36;
  const blockDefs = [
    { prefix: 'b0', layer: 'Layer 1', isGqa: false, title: 'Layer 1 (GDN+MoE)', paramBadge: '6.52B' },
    { prefix: 'b1', layer: 'Layer 2', isGqa: false, title: 'Layer 2 (GDN+MoE)', paramBadge: '6.52B' },
    { prefix: 'b2', layer: 'Layer 3', isGqa: false, title: 'Layer 3 (GDN+MoE)', paramBadge: '6.52B' },
    { prefix: 'b3', layer: 'Layer 4', isGqa: true, title: 'Layer 4 (GQA+MoE)', paramBadge: '6.56B' },
  ];

  blockDefs.forEach((b) => {
    const groupTopY = cursorY - 0.44;
    const mixParamsB = b.isGqa ? 0.11 : 0.07;
    const mixColor = b.isGqa ? '#7EA8E8' : '#52C79A';
    const mixKind = b.isGqa ? 'gqa' : 'gdn';

    const n1 = pushNode({
      id: `${b.prefix}-n1`,
      title: `${b.layer} · Qwen3_5MoeRMSNorm`,
      kind: 'norm',
      paramsB: 0.000004,
      paramsText: '4K',
      size: getSize('norm', 0.000004),
      color: '#5EEAD4',
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: '官方零中心归一化（1.0 + self.weight.float()），抑制深层混合架构与 RL 阶段权重漂移。',
      codeRange: RANGES.norm,
      upstreamLine: 1011,
    }, 0.72);
    edges.push({ from: prevId, to: n1.id, kind: 'data' });

    const mix = pushNode({
      id: `${b.prefix}-mix`,
      title: b.isGqa
        ? `${b.layer} · Qwen3_5MoeAttention (16:1 GQA)`
        : `${b.layer} · Qwen3_5MoeGatedDeltaNet`,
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
        ? '每 4 层占 1 层（15/60）：32Q:2KV 极致 16:1 GQA，带 q_norm/k_norm 与 torch.sigmoid(gate) 输出门控。'
        : '每 4 层占 3 层（45/60）：带深度可分离因果 Conv1d + 门控 Delta 递归规则，维护 O(1) 恒定状态。',
      codeRange: b.isGqa ? RANGES.gqa : RANGES.gdn,
      upstreamLine: b.isGqa ? 834 : 568,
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
      summary: 'Qwen3_5MoeDecoderLayer 中的残差直连：hidden_states = residual + hidden_states。',
      codeRange: RANGES.residual,
      upstreamLine: 1076,
    }, 0.42);
    // Pre-Norm Residual: branches strictly BEFORE input_layernorm (from previous layer output!) -> Add node a1
    edges.push({ from: mix.id, to: a1.id, kind: 'data' });
    edges.push({
      from: prevId,
      to: a1.id,
      kind: 'residual',
      arcOutX: scaleByParams ? 1.7 : 1.95,
    });

    const n2 = pushNode({
      id: `${b.prefix}-n2`,
      title: `${b.layer} · post_attention_layernorm`,
      kind: 'norm',
      paramsB: 0.000004,
      paramsText: '4K',
      size: getSize('norm', 0.000004),
      color: '#5EEAD4',
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: '稀疏 MoE 前馈入口的零中心 RMSNorm。',
      codeRange: RANGES.norm,
      upstreamLine: 1011,
    }, 0.42);
    edges.push({ from: a1.id, to: n2.id, kind: 'data' });

    const moe = pushNode({
      id: `${b.prefix}-moe`,
      title: `${b.layer} · Qwen3_5MoeSparseMoeBlock (512E)`,
      label: 'MoE (10/512+1)',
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
        '每层包含 512 个细粒度路由专家（3D 阵列中每步亮橙激活 Top-10）与 1 个门控共享专家（前左侧亮绿方块），单层总参 6.45B、激活仅 0.14B，在集群推理中依赖专家并行（EP）与 All-to-All 通信重叠。',
      codeRange: RANGES.moe,
      upstreamLine: 988,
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
      summary: 'MoE 输出与残差相加，向下流入下一层 DecoderLayer。',
      codeRange: RANGES.residual,
      upstreamLine: 1086,
    }, 0.42);
    // Pre-Norm MoE Residual: branches strictly BEFORE post_attention_layernorm (from a1!) -> Add node a2
    edges.push({ from: moe.id, to: a2.id, kind: 'data' });
    edges.push({
      from: a1.id,
      to: a2.id,
      kind: 'residual',
      arcOutX: scaleByParams ? 2.95 : 2.05,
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
    sub: '共 60 层',
    maxY: outerTopY,
    minY: cursorY - 0.3,
  };

  // 3. BOTTOM: Final RMSNorm -> LM Head -> Output (+ MTP Side Branch)
  const finalNorm = pushNode({
    id: 'final-norm',
    title: 'Final Qwen3_5MoeRMSNorm (self.norm)',
    kind: 'norm',
    paramsB: 0.000004,
    paramsText: '4K',
    size: getSize('norm', 0.000004),
    color: '#5EEAD4',
    inShape: '[B, S, 4096]',
    outShape: 'hₜ: [B, S, 4096]',
    summary: '第 60 层末端归一化，输出 last_hidden_state 供 LM Head 与 MTP 分支使用。',
    codeRange: RANGES.finalNorm,
    upstreamLine: 1396,
  }, 0.78);
  edges.push({ from: prevId, to: finalNorm.id, kind: 'data' });

  const lmHead = pushNode({
    id: 'lm-head',
    title: 'LM Head (self.lm_head)',
    label: 'LM Head',
    paramSubLabel: '1.02B',
    kind: 'lm',
    paramsB: 1.02,
    paramsText: '1.02B',
    size: getSize('lm', 1.02),
    color: '#E8B866',
    inShape: '[B, S, 4096]',
    outShape: '[B, S, 248320]',
    summary: 'Qwen3_5MoeForCausalLM 中的线性分类头（vocab_size=248,320），推理引擎的 MTP 分支亦复用此权重。',
    codeRange: RANGES.lmHead,
    upstreamLine: 1923,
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
    summary: '输出词表分布 Logits，采样生成主干下一 Token xₜ₊₁。',
    codeRange: RANGES.output,
    upstreamLine: 1979,
  }, 0.56);
  edges.push({ from: lmHead.id, to: outNode.id, kind: 'data' });

  const mtpSize = getSize('mtp', 0.55);
  const mtpNode: ChainNodeInfo = {
    id: 'mtp',
    title: 'MTP 投机解码模块（可选 · 共享 LM Head）',
    label: 'MTP (可选·×k)',
    paramSubLabel: '~0.55B',
    kind: 'mtp',
    paramsB: 0.55,
    paramsText: '1 层权重 (~0.55B) · 支持串行展开 k 步',
    pos: [scaleByParams ? 3.25 : 2.95, lmHead.pos[1], 0],
    size: mtpSize,
    color: '#D97757',
    inShape: 'hₜ → hₜ¹ → … → hₜᵏ',
    outShape: 'xₜ₊₂ … xₜ₊ₖ₊₁ (Shared LM Head)',
    summary:
      '串行多 Token 预测分支（checkpoint 内置 1 层 MTP 权重）。训练期提供多步规划监督；推理期作为可选投机解码模块，由 vLLM / SGLang 沿链递归展开 k 步并复用主干 LM Head，提升低 Batch 解码吞吐。',
    codeRange: RANGES.mtp,
    upstreamLine: 1917,
  };
  nodes.push(mtpNode);
  edges.push({ from: finalNorm.id, to: mtpNode.id, kind: 'optional' });
  edges.push({ from: mtpNode.id, to: mtpNode.id, kind: 'chain' });
  edges.push({ from: mtpNode.id, to: lmHead.id, kind: 'reuse' });

  return { nodes, edges, groups, outerRepeat };
}

export const QWEN35_CHAIN_NODES = buildQwen35VerticalChain(false).nodes;

export const TENSOR_JOURNEY: {
  nodeId: string;
  label: string;
  color: string;
  join?: 'arrow' | 'plus';
}[] = [
  { nodeId: 'input', label: 'Input [B,S]', color: '#7DD3FC' },
  { nodeId: 'embed', label: 'Embed · 4096', color: '#E879A9', join: 'arrow' },
  { nodeId: 'b0-mix', label: '3× GDN (2MB/L)', color: '#52C79A', join: 'arrow' },
  { nodeId: 'b3-mix', label: '1× GQA (KV 2KB/T)', color: '#7EA8E8', join: 'arrow' },
  { nodeId: 'b3-moe', label: 'MoE (10/512+1)', color: '#E38C5C', join: 'arrow' },
  { nodeId: 'lm-head', label: 'LM Head · 248K', color: '#E8B866', join: 'arrow' },
  { nodeId: 'mtp', label: 'MTP (可选·×k)', color: '#D97757', join: 'plus' },
];
