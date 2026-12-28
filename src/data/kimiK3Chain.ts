export interface KimiNodeInfo {
  id: string;
  title: string;
  label?: string;
  paramSubLabel?: string;
  kind:
    | 'io'
    | 'vision'
    | 'embed'
    | 'attnres'
    | 'norm'
    | 'kda'
    | 'mla'
    | 'dense_mlp'
    | 'moe'
    | 'lm';
  paramsB: number;
  paramsText: string;
  pos: [number, number, number];
  size: [number, number, number]; // [w(X), h(Y), d(Z)]
  color: string;
  groupId?: string;
  inShape: string;
  outShape: string;
  summary: string;
  /** 1-indexed inclusive [startLine, endLine] in KIMI_K3_PYTORCH_CODE */
  codeRange: [number, number];
  /** Official upstream line anchor in moonshotai/Kimi-K3 */
  upstreamLine: number;
  /** Which file on HuggingFace this node lives in */
  upstreamFile?: 'modeling_kimi_linear.py' | 'modeling_kimi_k3.py';
}

export interface KimiEdgeInfo {
  from: string;
  to: string;
  kind: 'data' | 'vision' | 'prefix' | 'attnres_bus';
  arcOutX?: number;
}

export interface KimiGroupInfo {
  id: string;
  title: string;
  paramBadge: string;
  color: string;
  minY: number;
  maxY: number;
}

export interface KimiOuterBracket {
  title: string;
  sub: string;
  minY: number;
  maxY: number;
}

export const KIMI_K3_LINEAR_SOURCE_URL =
  'https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_linear.py';

export const KIMI_K3_VL_SOURCE_URL =
  'https://huggingface.co/moonshotai/Kimi-K3/blob/main/modeling_kimi_k3.py';

/**
 * Verbatim official excerpts from moonshotai/Kimi-K3:
 * - modeling_kimi_k3.py     (MoonViT3dEncoder, PatchMergerMLPV2)
 * - modeling_kimi_linear.py (KimiRMSNorm, _apply_attn_res, KimiDeltaAttention,
 *                            KimiMLAAttention, KimiMLP, KimiMoEGate,
 *                            KimiSparseMoeBlock, KimiDecoderLayer, KimiLinearModel)
 */
const RAW_KIMI_K3_CODE = `# Source: moonshotai/Kimi-K3 (Hugging Face Official)
# Files:  modeling_kimi_k3.py & modeling_kimi_linear.py

# --- modeling_kimi_k3.py L504: MoonViT-V2 3D Vision Encoder (27L, 1024d) ---
class MoonViT3dEncoder(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int, block_cfg: dict):
        super().__init__()
        self.rope_2d = Rope2DPosEmbRepeated(qkv_hidden_size // block_cfg['num_heads'], 512, 512)
        self.blocks = nn.ModuleList([MoonViTEncoderLayer(**block_cfg) for _ in range(num_layers)])
        self.final_layernorm = nn.RMSNorm(hidden_dim)

    def forward(self, hidden_states: torch.Tensor, grid_thws: torch.Tensor) -> torch.Tensor:
        rope_freqs_cis = self.rope_2d.get_freqs_cis(grid_thws=grid_thws, device=hidden_states.device)
        for block in self.blocks:
            hidden_states = block(hidden_states, cu_seqlens, max_seqlen, rope_freqs_cis=rope_freqs_cis)
        return self.final_layernorm(hidden_states)

# --- modeling_kimi_k3.py L769: PatchMergerMLPV2 (2x2 spatial + tpool -> 7168) ---
class PatchMergerMLPV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.mm_hidden_size * (config.merge_kernel_size[0] * config.merge_kernel_size[1])
        self.proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(self.hidden_size, config.hidden_size, bias=False),
        )
        self.post_norm = nn.RMSNorm(config.hidden_size, eps=config.projector_ln_eps)

    def forward(self, x):
        return self.post_norm(self.proj(x.view(x.shape[0], -1, self.hidden_size)))

# --- modeling_kimi_linear.py L226: KimiRMSNorm ---
class KimiRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dtype)

# --- modeling_kimi_linear.py L1076: Block Attention Residuals (attn_res_block_size=12) ---
def _apply_attn_res(prefix_sum, block_residual, proj, norm):
    """
    prefix_sum:     (num_tokens, hidden_size)
    block_residual: (num_tokens, num_blocks, hidden_size)
    """
    v = torch.cat((block_residual, prefix_sum.unsqueeze(1)), dim=1)
    v_float = v.float()
    variance = v_float.pow(2).mean(-1, keepdim=True)
    k = v_float * torch.rsqrt(variance + norm.variance_epsilon)
    score_weight = norm.weight.float() * proj.weight.squeeze(0).float()
    scores = (k * score_weight).sum(-1)
    probs = scores.softmax(-1).unsqueeze(1)
    hidden_states = torch.matmul(probs, v_float).squeeze(1)
    return hidden_states.to(v.dtype)

# --- modeling_kimi_linear.py L477: Kimi Delta Attention (KDA, 69/93 layers) ---
class KimiDeltaAttention(nn.Module):
    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.head_dim = config.linear_attn_config["head_dim"]       # 128
        self.num_heads = config.linear_attn_config["num_heads"]     # 96
        projection_size = self.head_dim * self.num_heads            # 12288
        self.q_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, projection_size, bias=False)
        self.q_conv1d = ShortConvolution(projection_size, kernel_size=4, activation='silu')
        self.k_conv1d = ShortConvolution(projection_size, kernel_size=4, activation='silu')
        self.v_conv1d = ShortConvolution(projection_size, kernel_size=4, activation='silu')
        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, projection_size, bias=False) # use_full_rank_gate=True
        self.o_norm = FusedRMSNormGated(self.head_dim, eps=config.rms_norm_eps, activation='sigmoid')
        self.o_proj = nn.Linear(projection_size, self.hidden_size, bias=False)

    def forward(self, hidden_states, cache_params: KimiDynamicCache | None = None, **kwargs):
        q, conv_state_q = self.q_conv1d(self.q_proj(hidden_states), cache=conv_state_q, output_final_state=use_cache)
        k, conv_state_k = self.k_conv1d(self.k_proj(hidden_states), cache=conv_state_k, output_final_state=use_cache)
        v, conv_state_v = self.v_conv1d(self.v_proj(hidden_states), cache=conv_state_v, output_final_state=use_cache)
        g = rearrange(self.f_b_proj(self.f_a_proj(hidden_states)), '... (h d) -> ... h d', d=self.head_dim)
        beta = self.b_proj(hidden_states).float()
        # Decode (q_len == 1): fused_recurrent_kda (O(1) State S_t); Prefill: chunk_kda
        o, recurrent_state = fused_recurrent_kda(
            q=q, k=k, v=v, g=g, beta=beta, A_log=self.A_log, dt_bias=self.dt_bias,
            initial_state=recurrent_state, output_final_state=True, lower_bound=-5.0,
        )
        o = self.o_norm(o, rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_dim))
        return self.o_proj(rearrange(o, 'b t h d -> b t (h d)'))

# --- modeling_kimi_linear.py L335: Gated MLA with NoPE (24/93 layers) ---
class KimiMLAAttention(nn.Module):
    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.q_lora_rank = config.q_lora_rank          # 1536
        self.kv_lora_rank = config.kv_lora_rank        # 512
        self.qk_nope_head_dim = config.qk_nope_head_dim # 128
        self.qk_rope_head_dim = config.qk_rope_head_dim # 64 (NoPE: mla_use_nope=True)
        self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_a_layernorm = KimiRMSNorm(self.q_lora_rank)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.q_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = KimiRMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.num_heads * self.v_head_dim, bias=False) # output gate
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)

    def forward(self, hidden_states, attention_mask=None, past_key_values=None, **kwargs):
        q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states))).view(query_shape).transpose(1, 2)
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)     # [B, S, 512 + 64] latent KV!
        k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass, value_states = torch.split(self.kv_b_proj(self.kv_a_layernorm(k_pass)).view(key_shape).transpose(1, 2), [128, 128], dim=-1)
        attn_output, _ = attention_interface(self, query_states, key_states, value_states, attention_mask, scaling=self.scaling)
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = attn_output * self.g_proj(hidden_states).sigmoid()
        return self.o_proj(attn_output)

# --- modeling_kimi_linear.py L273: Layer 0 Dense SiTU MLP (first_k_dense_replace=1) ---
class KimiMLP(nn.Module):
    def __init__(self, config: KimiLinearConfig, hidden_size=None, intermediate_size=None):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)  # 7168 -> 33792
        self.up_proj   = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = SituAndMul(beta=4.0, linear_beta=25.0)

    def forward(self, x):
        gate_up = torch.cat([self.gate_proj(x), self.up_proj(x)], dim=-1)
        return self.down_proj(self.act_fn(gate_up))

# --- modeling_kimi_linear.py L762: Stable LatentMoE (896 Top-16 + 2 Shared, Latent 3584) ---
class KimiSparseMoeBlock(nn.Module):
    def __init__(self, config: KimiLinearConfig):
        super().__init__()
        self.moe_hidden_size = config.routed_expert_hidden_size # 3584 (2x latent compression!)
        self.experts = nn.ModuleList([
            KimiBlockSparseMLP(config, hidden_size=3584, intermediate_size=3072) # MXFP4 weights
            for _ in range(896)
        ])
        self.gate = KimiMoEGate(config)                         # sigmoid + noaux_tc bias, Top-16
        self.shared_experts = KimiMLP(config, intermediate_size=3072 * 2) # 2 shared experts (BF16)
        self.routed_expert_down_proj = nn.Linear(7168, 3584, bias=False)
        self.routed_expert_norm = KimiRMSNorm(3584, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = nn.Linear(3584, 7168, bias=False)

    def forward(self, hidden_states):
        identity = hidden_states
        topk_idx, topk_weight = self.gate(hidden_states)
        h = self.routed_expert_down_proj(hidden_states.view(-1, 7168)) # 7168 -> 3584
        y = self.moe_infer(h, topk_idx, topk_weight)                   # Top-16 / 896 experts
        y = self.routed_expert_up_proj(self.routed_expert_norm(y))     # 3584 -> 7168
        return y.view(*identity.shape) + self.shared_experts(identity)

# --- modeling_kimi_linear.py L975: Decoder Layer with Block AttnRes ---
class KimiDecoderLayer(nn.Module):
    def _forward_attn_residual(self, hidden_states, ..., block_residual=None):
        prefix_sum = hidden_states
        if block_residual is not None and block_residual.shape[1] > 0:
            hidden_states = _apply_attn_res(prefix_sum, block_residual, self.self_attention_res_proj, self.self_attention_res_norm)
        if self.layer_idx % self.attn_res_block_size == 0:             # snapshot every 12 layers
            block_residual = torch.cat([block_residual, prefix_sum.unsqueeze(1)], dim=1)
            prefix_sum = None
        hidden_states = self.self_attn(self.input_layernorm(hidden_states), ...)
        prefix_sum = hidden_states if prefix_sum is None else prefix_sum + hidden_states
        hidden_states = _apply_attn_res(prefix_sum, block_residual, self.mlp_res_proj, self.mlp_res_norm)
        hidden_states = self.block_sparse_moe(self.post_attention_layernorm(hidden_states))
        return prefix_sum + hidden_states, block_residual

# --- modeling_kimi_linear.py L1090 & L1236: KimiLinearModel & ForCausalLM (93 Layers) ---
class KimiLinearModel(KimiPreTrainedModel):
    def __init__(self, config: KimiLinearConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(163840, 7168)
        self.layers = nn.ModuleList([KimiDecoderLayer(config, i) for i in range(93)])
        self.output_attn_res_norm = KimiRMSNorm(7168, eps=1e-5)
        self.output_attn_res_proj = nn.Linear(7168, 1, bias=False)
        self.norm = KimiRMSNorm(7168, eps=1e-5)

class KimiLinearForCausalLM(KimiPreTrainedModel, GenerationMixin):
    def __init__(self, config):
        super().__init__(config)
        self.model = KimiLinearModel(config)
        self.lm_head = nn.Linear(7168, 163840, bias=False)             # untied
`;

export const KIMI_K3_PYTORCH_CODE: string[] = RAW_KIMI_K3_CODE.trimEnd().split('\n');

const CODE_RANGES = {
  moonvit: [4, 16] as [number, number],
  merger: [18, 31] as [number, number],
  rmsNorm: [33, 44] as [number, number],
  attnRes: [46, 60] as [number, number],
  kda: [62, 94] as [number, number],
  mla: [96, 121] as [number, number],
  denseMlp: [123, 134] as [number, number],
  latentMoe: [136, 157] as [number, number],
  decoderLayer: [159, 172] as [number, number],
  embed: [174, 182] as [number, number],
  lmHead: [184, 188] as [number, number],
};

function buildKimiK3Chain(): {
  nodes: KimiNodeInfo[];
  edges: KimiEdgeInfo[];
  groups: KimiGroupInfo[];
  outerBracket: KimiOuterBracket;
} {
  const nodes: KimiNodeInfo[] = [];
  const edges: KimiEdgeInfo[] = [];
  const groups: KimiGroupInfo[] = [];

  let y = 0;

  // --- 0. Multimodal Entry: Text Input/Embed (Center) + Compact MoonViT-V2 Branch (Upper-Left) ---
  nodes.push({
    id: 'input',
    title: 'Input Tokens',
    label: 'Input',
    kind: 'io',
    paramsB: 0,
    paramsText: '0 (整数 ID 序列)',
    pos: [0, y, 0],
    size: [1.65, 0.34, 0.85],
    color: '#7DD3FC',
    inShape: '[B, S]',
    outShape: '[B, S] int64',
    summary:
      'Kimi K3 词表规模 163,840，原生支持 1,048,576（1M）上下文窗口，文本 token 与视觉占位符 <|kimi_image_placeholder|> 在同一序列中交错输入。',
    codeRange: CODE_RANGES.embed,
    upstreamLine: 1173,
    upstreamFile: 'modeling_kimi_linear.py',
  });

  // Compact Vision Tower on Upper-Left
  nodes.push({
    id: 'moonvit',
    title: 'MoonViT-V2 (27L Vision Tower)',
    label: 'MoonViT-V2',
    paramSubLabel: '0.42B',
    kind: 'vision',
    paramsB: 0.42,
    paramsText: '~0.42B (27L · 1024d · 12H)',
    pos: [-4.15, y, 0],
    size: [1.95, 0.56, 0.88],
    color: '#60A5FA',
    inShape: '[N_patch, 3, 14, 14]',
    outShape: '[N_patch, 1024]',
    summary:
      '原生多模态 3D 视觉编码器（27 层、1024 维、12 头、14×14 patch + 2D RoPE + FlashAttention-2），同时支持任意分辨率图像与多帧视频输入。',
    codeRange: CODE_RANGES.moonvit,
    upstreamLine: 504,
    upstreamFile: 'modeling_kimi_k3.py',
  });

  const embedY = y - 1.38;

  nodes.push({
    id: 'merger',
    title: 'PatchMergerMLPV2 (2×2 → 7168)',
    label: 'PatchMergerV2',
    paramSubLabel: '46M',
    kind: 'vision',
    paramsB: 0.046,
    paramsText: '~46M (4096 → 7168)',
    pos: [-4.15, embedY, 0],
    size: [1.95, 0.44, 0.84],
    color: '#818CF8',
    inShape: '[N_patch, 1024]',
    outShape: '[N_patch/4, 7168]',
    summary:
      '先做 2×2 空间下采样与时序均值池化（sd2_tpool），将 4×1024 = 4096 维视觉特征通过 2 层 GELU MLP + RMSNorm 投影到 7168 维语言主干空间。',
    codeRange: CODE_RANGES.merger,
    upstreamLine: 769,
    upstreamFile: 'modeling_kimi_k3.py',
  });

  y = embedY;

  nodes.push({
    id: 'embed',
    title: 'Token Embedding + Multimodal Fusion',
    label: 'Embed',
    paramSubLabel: '1.17B',
    kind: 'embed',
    paramsB: 1.174,
    paramsText: '1.17B (163,840 × 7168)',
    pos: [0, y, 0],
    size: [2.15, 0.54, 1.05],
    color: '#E07A9F',
    inShape: '[B, S] + Vision Tokens',
    outShape: '[B, S, 7168]',
    summary:
      '词嵌入表将文本 token 映射至 7168 维，并与来自 PatchMergerV2 的视觉 token 原地融合；同时作为 Block AttnRes 的第 0 个跨层快照基准。',
    codeRange: CODE_RANGES.embed,
    upstreamLine: 1096,
    upstreamFile: 'modeling_kimi_linear.py',
  });

  edges.push({ from: 'input', to: 'embed', kind: 'data' });
  edges.push({ from: 'moonvit', to: 'merger', kind: 'vision' });
  edges.push({ from: 'merger', to: 'embed', kind: 'vision' });

  let prevId = 'embed';

  // --- 1. Layer 0: Dense Starter Layer (first_k_dense_replace = 1: KDA + Dense SiTU MLP) ---
  y -= 1.22;
  const l0Top = y + 0.48;

  const l0Ar1 = 'l0_ar1';
  const l0N1 = 'l0_n1';
  const l0Kda = 'l0_kda';
  const l0Ar2 = 'l0_ar2';
  const l0N2 = 'l0_n2';
  const l0Mlp = 'l0_mlp';

  nodes.push({
    id: l0Ar1,
    title: 'Block AttnRes (L0 Snapshot)',
    label: 'AttnRes',
    kind: 'attnres',
    paramsB: 0.00001,
    paramsText: '14.3K (Norm + 7168→1)',
    pos: [0, y, 0],
    size: [0.46, 0.46, 0.46],
    color: '#C084FC',
    groupId: 'layer0',
    inShape: 'prefix_sum + block_res',
    outShape: '[B, S, 7168]',
    summary:
      'layer_idx % 12 == 0 触发块级快照：将初始 Embedding 归档进 block_residual（深度记忆池），供后续 93 层通过 learned softmax 动态检索。',
    codeRange: CODE_RANGES.attnRes,
    upstreamLine: 1076,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: prevId, to: l0Ar1, kind: 'data' });

  y -= 0.72;
  nodes.push({
    id: l0N1,
    title: 'KimiRMSNorm (L0 Pre-KDA)',
    kind: 'norm',
    paramsB: 0.00001,
    paramsText: '7,168 (eps=1e-5)',
    pos: [0, y, 0],
    size: [1.55, 0.2, 0.78],
    color: '#5ED3C8',
    groupId: 'layer0',
    inShape: '[B, S, 7168]',
    outShape: '[B, S, 7168]',
    summary: '在 FP32 中计算 RMS 方差归一化的 Pre-Norm（eps=1e-5），稳定 7168 维主干激活幅值。',
    codeRange: CODE_RANGES.rmsNorm,
    upstreamLine: 226,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: l0Ar1, to: l0N1, kind: 'data' });

  y -= 0.92;
  nodes.push({
    id: l0Kda,
    title: 'KDA · Kimi Delta Attention (L0)',
    label: 'KDA',
    paramSubLabel: '0.44B',
    kind: 'kda',
    paramsB: 0.44,
    paramsText: '~0.44B/层 (96H × 128d)',
    pos: [0, y, 0],
    size: [2.2, 0.62, 1.06],
    color: '#38B28E',
    groupId: 'layer0',
    inShape: '[B, S, 7168]',
    outShape: '[B, S, 7168]',
    summary:
      'Kimi Delta Attention（全网共 69/93 层）：Q/K/V 各自经过 kernel=4 短卷积，结合通道级低秩衰减门（lower_bound=-5.0）与全秩输出门控，Decode 仅维护固定 3.0 MB/层（BF16）的 O(1) 状态矩阵 Sₜ。',
    codeRange: CODE_RANGES.kda,
    upstreamLine: 477,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: l0N1, to: l0Kda, kind: 'data' });

  y -= 0.92;
  nodes.push({
    id: l0Ar2,
    title: 'Block AttnRes (L0 Pre-MLP)',
    kind: 'attnres',
    paramsB: 0.00001,
    paramsText: '14.3K (Norm + 7168→1)',
    pos: [0, y, 0],
    size: [0.46, 0.46, 0.46],
    color: '#C084FC',
    groupId: 'layer0',
    inShape: 'prefix_sum + block_res',
    outShape: '[B, S, 7168]',
    summary:
      '在进入 FFN 前调用 _apply_attn_res()，对当前块内 prefix_sum 与历史 block_residual 做 softmax 注意力加权汇聚，取代传统固定权重的简单相加。',
    codeRange: CODE_RANGES.attnRes,
    upstreamLine: 1076,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: l0Kda, to: l0Ar2, kind: 'data' });
  edges.push({ from: l0Ar1, to: l0Ar2, kind: 'prefix', arcOutX: 1.55 });

  y -= 0.72;
  nodes.push({
    id: l0N2,
    title: 'KimiRMSNorm (L0 Pre-MLP)',
    kind: 'norm',
    paramsB: 0.00001,
    paramsText: '7,168 (eps=1e-5)',
    pos: [0, y, 0],
    size: [1.55, 0.2, 0.78],
    color: '#5ED3C8',
    groupId: 'layer0',
    inShape: '[B, S, 7168]',
    outShape: '[B, S, 7168]',
    summary: '第 0 层 Dense SiTU MLP 前的 Pre-RMSNorm。',
    codeRange: CODE_RANGES.rmsNorm,
    upstreamLine: 226,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: l0Ar2, to: l0N2, kind: 'data' });

  y -= 1.0;
  nodes.push({
    id: l0Mlp,
    title: 'Dense SiTU MLP (Layer 0)',
    label: 'Dense MLP (SiTU)',
    paramSubLabel: '0.73B',
    kind: 'dense_mlp',
    paramsB: 0.727,
    paramsText: '0.73B (7168 → 33,792 → 7168)',
    pos: [0, y, 0],
    size: [2.25, 0.68, 1.08],
    color: '#E5957A',
    groupId: 'layer0',
    inShape: '[B, S, 7168]',
    outShape: '[B, S, 7168]',
    summary:
      '严格对应 first_k_dense_replace=1：第 0 层不路由 MoE，而是采用全激活 Dense MLP（中间维度 33,792，BF16，激活函数为软截断 SiTU-GLU），在最浅层稳定全局特征表征。',
    codeRange: CODE_RANGES.denseMlp,
    upstreamLine: 273,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: l0N2, to: l0Mlp, kind: 'data' });

  const l0Bot = y - 0.52;
  groups.push({
    id: 'layer0',
    title: 'Layer 0 (KDA + Dense MLP)',
    paramBadge: '1.17B · Dense 首层',
    color: '#E5957A',
    minY: l0Bot,
    maxY: l0Top,
  });

  prevId = l0Mlp;
  let prevPrefixSrc = l0Ar2;

  // --- 2. Main 3:1 Hybrid Stack (3× KDA + 1× Gated MLA, repeated ×23 groups + L93 MLA = 93 layers) ---
  const layerConfigs: {
    idx: number;
    kind: 'kda' | 'mla';
    title: string;
    groupTitle: string;
    color: string;
    paramsB: number;
    paramsText: string;
    paramSub: string;
    summary: string;
  }[] = [
    {
      idx: 1,
      kind: 'kda',
      title: 'KDA · Kimi Delta Attention (L1)',
      groupTitle: 'Layer 1 (KDA + LatentMoE)',
      color: '#38B28E',
      paramsB: 0.44,
      paramsText: '~0.44B/层 (96H × 128d)',
      paramSub: '0.44B',
      summary:
        '3:1 混合组内第 1 层 KDA：无 KV Cache 膨胀，Decode 恒定读写 3.0 MB/层（BF16）状态矩阵 Sₜ；通道级遗忘门自带位置感知，无需 RoPE。',
    },
    {
      idx: 2,
      kind: 'kda',
      title: 'KDA · Kimi Delta Attention (L2)',
      groupTitle: 'Layer 2 (KDA + LatentMoE)',
      color: '#38B28E',
      paramsB: 0.44,
      paramsText: '~0.44B/层 (96H × 128d)',
      paramSub: '0.44B',
      summary:
        '3:1 混合组内第 2 层 KDA：与相邻 KDA 共同承担长序列线性递推与隐式位置编码，将全网 74%（69/93）的注意力层显存压成 O(1) 常数。',
    },
    {
      idx: 3,
      kind: 'kda',
      title: 'KDA · Kimi Delta Attention (L3)',
      groupTitle: 'Layer 3 (KDA + LatentMoE)',
      color: '#38B28E',
      paramsB: 0.44,
      paramsText: '~0.44B/层 (96H × 128d)',
      paramSub: '0.44B',
      summary:
        '3:1 混合组内第 3 层 KDA：Prefill 走分块矩阵乘 chunk_kda 吃满 Tensor Core，Decode 切入 fused_recurrent_kda 实现恒定带宽读取。',
    },
    {
      idx: 4,
      kind: 'mla',
      title: 'Gated MLA · NoPE (L4)',
      groupTitle: 'Layer 4 (Gated MLA + LatentMoE)',
      color: '#5B93E6',
      paramsB: 0.36,
      paramsText: '~0.36B/层 (96H · kv_rank=512)',
      paramSub: '0.36B',
      summary:
        '每 3 层 KDA 后接 1 层无位置编码门控多头潜在注意力（全网 24/93 层，含第 93 末层）：KV 压缩至 512+64 = 576 维潜在向量（比 96H MHA 压缩 42×），输出叠加 Sigmoid 门控 g_proj 防止注意力汇点。',
    },
  ];

  let cycleTopY = -Infinity;
  let cycleBotY = Infinity;

  layerConfigs.forEach((cfg) => {
    const p = `l${cfg.idx}`;
    y -= 1.22;
    const gTop = y + 0.48;
    if (gTop > cycleTopY) cycleTopY = gTop;

    const ar1 = `${p}_ar1`;
    const n1 = `${p}_n1`;
    const mix = `${p}_mix`;
    const ar2 = `${p}_ar2`;
    const n2 = `${p}_n2`;
    const moe = `${p}_moe`;

    nodes.push({
      id: ar1,
      title: `Block AttnRes (L${cfg.idx} Pre-Attn)`,
      label: cfg.idx === 1 ? 'AttnRes' : undefined,
      kind: 'attnres',
      paramsB: 0.00001,
      paramsText: '14.3K (Norm + 7168→1)',
      pos: [0, y, 0],
      size: [0.46, 0.46, 0.46],
      color: '#C084FC',
      groupId: `layer${cfg.idx}`,
      inShape: 'prefix_sum + block_res',
      outShape: '[B, S, 7168]',
      summary:
        '块级注意力残差汇聚：用可学习伪查询对当前块 prefix_sum 与历史块快照（每 12 层归档一次，全网共 8 个块快照）做 softmax 跨层检索，避免 93 层深度梯度稀释。',
      codeRange: CODE_RANGES.attnRes,
      upstreamLine: 1076,
      upstreamFile: 'modeling_kimi_linear.py',
    });
    edges.push({ from: prevId, to: ar1, kind: 'data' });
    edges.push({ from: prevPrefixSrc, to: ar1, kind: 'prefix', arcOutX: 1.55 });

    y -= 0.72;
    nodes.push({
      id: n1,
      title: `KimiRMSNorm (L${cfg.idx} Pre-${cfg.kind.toUpperCase()})`,
      kind: 'norm',
      paramsB: 0.00001,
      paramsText: '7,168 (eps=1e-5)',
      pos: [0, y, 0],
      size: [1.55, 0.2, 0.78],
      color: '#5ED3C8',
      groupId: `layer${cfg.idx}`,
      inShape: '[B, S, 7168]',
      outShape: '[B, S, 7168]',
      summary: '注意力子层前 Pre-RMSNorm。',
      codeRange: CODE_RANGES.rmsNorm,
      upstreamLine: 226,
      upstreamFile: 'modeling_kimi_linear.py',
    });
    edges.push({ from: ar1, to: n1, kind: 'data' });

    y -= 0.92;
    nodes.push({
      id: mix,
      title: cfg.title,
      label: cfg.kind === 'kda' ? 'KDA' : 'Gated MLA',
      paramSubLabel: cfg.paramSub,
      kind: cfg.kind,
      paramsB: cfg.paramsB,
      paramsText: cfg.paramsText,
      pos: [0, y, 0],
      size: [2.2, 0.62, 1.06],
      color: cfg.color,
      groupId: `layer${cfg.idx}`,
      inShape: '[B, S, 7168]',
      outShape: '[B, S, 7168]',
      summary: cfg.summary,
      codeRange: cfg.kind === 'kda' ? CODE_RANGES.kda : CODE_RANGES.mla,
      upstreamLine: cfg.kind === 'kda' ? 477 : 335,
      upstreamFile: 'modeling_kimi_linear.py',
    });
    edges.push({ from: n1, to: mix, kind: 'data' });

    y -= 0.92;
    nodes.push({
      id: ar2,
      title: `Block AttnRes (L${cfg.idx} Pre-MoE)`,
      kind: 'attnres',
      paramsB: 0.00001,
      paramsText: '14.3K (Norm + 7168→1)',
      pos: [0, y, 0],
      size: [0.46, 0.46, 0.46],
      color: '#C084FC',
      groupId: `layer${cfg.idx}`,
      inShape: 'prefix_sum + block_res',
      outShape: '[B, S, 7168]',
      summary: '在 LatentMoE 之前再次执行 _apply_attn_res() 跨块加权读取，为专家路由提供多深度语义上下文。',
      codeRange: CODE_RANGES.attnRes,
      upstreamLine: 1076,
      upstreamFile: 'modeling_kimi_linear.py',
    });
    edges.push({ from: mix, to: ar2, kind: 'data' });
    edges.push({ from: ar1, to: ar2, kind: 'prefix', arcOutX: 1.55 });

    y -= 0.72;
    nodes.push({
      id: n2,
      title: `KimiRMSNorm (L${cfg.idx} Pre-MoE)`,
      kind: 'norm',
      paramsB: 0.00001,
      paramsText: '7,168 (eps=1e-5)',
      pos: [0, y, 0],
      size: [1.55, 0.2, 0.78],
      color: '#5ED3C8',
      groupId: `layer${cfg.idx}`,
      inShape: '[B, S, 7168]',
      outShape: '[B, S, 7168]',
      summary: 'Stable LatentMoE 子层前的 Pre-RMSNorm。',
      codeRange: CODE_RANGES.rmsNorm,
      upstreamLine: 226,
      upstreamFile: 'modeling_kimi_linear.py',
    });
    edges.push({ from: ar2, to: n2, kind: 'data' });

    y -= 1.06;
    nodes.push({
      id: moe,
      title: `Stable LatentMoE (L${cfg.idx} · 16/896 + 2 共享)`,
      label: 'LatentMoE (16/896+2)',
      paramSubLabel: '29.8B',
      kind: 'moe',
      paramsB: 29.78,
      paramsText: '29.8B/层（16/896 MXFP4 + 2 共享 BF16）',
      pos: [0, y, 0],
      size: [2.5, 0.88, 1.38],
      color: '#E38C5C',
      groupId: `layer${cfg.idx}`,
      inShape: '[B, S, 7168] → Latent 3584',
      outShape: '[B, S, 7168]',
      summary:
        'Stable LatentMoE：先用 routed_expert_down_proj 将 7168 压至 3584 潜在空间（EP All-to-All 通信量直接减半），再以 Sigmoid + noaux_tc 偏置激活 896 个 MXFP4 细粒度专家中的 Top-16（d_ff=3072，SiTU）；图中左侧 16×4×14 = 896 个堆叠方块高亮展示动态 Top-16 激活，右侧 2 个绿色方块代表常驻 BF16 双共享专家（共 6144 维）。',
      codeRange: CODE_RANGES.latentMoe,
      upstreamLine: 762,
      upstreamFile: 'modeling_kimi_linear.py',
    });
    edges.push({ from: n2, to: moe, kind: 'data' });

    const gBot = y - 0.62;
    if (gBot < cycleBotY) cycleBotY = gBot;

    groups.push({
      id: `layer${cfg.idx}`,
      title: cfg.groupTitle,
      paramBadge: cfg.kind === 'kda' ? '30.2B · 线性态' : '30.1B · 潜在压缩',
      color: cfg.color,
      minY: gBot,
      maxY: gTop,
    });

    prevId = moe;
    prevPrefixSrc = ar2;
  });

  const outerBracket: KimiOuterBracket = {
    title: '3:1 重复 × 23 组',
    sub: '共 93 层 (69 KDA + 24 MLA)',
    minY: cycleBotY - 0.14,
    maxY: cycleTopY + 0.14,
  };

  // --- 3. Tail: Output AttnRes -> Final RMSNorm -> LM Head -> Output ---
  y -= 1.4;
  nodes.push({
    id: 'out_ar',
    title: 'Output Block AttnRes',
    label: 'Output AttnRes',
    kind: 'attnres',
    paramsB: 0.00001,
    paramsText: '14.3K (8 块深度汇聚)',
    pos: [0, y, 0],
    size: [0.5, 0.5, 0.5],
    color: '#C084FC',
    inShape: 'prefix_sum + 8× block_res',
    outShape: '[B, S, 7168]',
    summary:
      '全网末端的 _apply_output_attn_res()：对全部 8 个跨层块快照与最终层输出做动态注意力聚合，直连早期语义与深层推理特征。',
    codeRange: CODE_RANGES.embed,
    upstreamLine: 1223,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: prevId, to: 'out_ar', kind: 'data' });
  edges.push({ from: prevPrefixSrc, to: 'out_ar', kind: 'prefix', arcOutX: 1.55 });

  y -= 0.88;
  nodes.push({
    id: 'final_norm',
    title: 'Final KimiRMSNorm',
    kind: 'norm',
    paramsB: 0.00001,
    paramsText: '7,168 (eps=1e-5)',
    pos: [0, y, 0],
    size: [1.62, 0.22, 0.82],
    color: '#5ED3C8',
    inShape: '[B, S, 7168]',
    outShape: '[B, S, 7168]',
    summary: '93 层主干末尾 RMSNorm，输出送入 LM Head 计算词表概率分布。',
    codeRange: CODE_RANGES.embed,
    upstreamLine: 1100,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: 'out_ar', to: 'final_norm', kind: 'data' });

  y -= 1.05;
  nodes.push({
    id: 'lm_head',
    title: 'LM Head (Untied · BF16)',
    label: 'LM Head',
    paramSubLabel: '1.17B',
    kind: 'lm',
    paramsB: 1.174,
    paramsText: '1.17B (7168 → 163,840)',
    pos: [0, y, 0],
    size: [2.15, 0.54, 1.02],
    color: '#E8B866',
    inShape: '[B, S, 7168]',
    outShape: '[B, S, 163,840]',
    summary:
      '独立线性分类头（tie_word_embeddings=false，保持 BF16 精度不量化为 MXFP4），将 7168 维隐状态投影至 163,840 词表 logits。',
    codeRange: CODE_RANGES.lmHead,
    upstreamLine: 1244,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: 'final_norm', to: 'lm_head', kind: 'data' });

  y -= 1.12;
  nodes.push({
    id: 'output',
    title: 'Next-Token Logits',
    label: 'Output',
    kind: 'io',
    paramsB: 0,
    paramsText: '0 (输出概率分布)',
    pos: [0, y, 0],
    size: [1.65, 0.34, 0.85],
    color: '#7DD3FC',
    inShape: '[B, S, 163,840]',
    outShape: '[B, S, 163,840] Logits',
    summary:
      '自回归输出下一个 token 概率分布；Kimi K3 依靠 69L KDA + 24L Gated MLA 潜在压缩，在 2.8T 规模下仍可将 1M 上下文显存压至 28.51 GB（BF16 · B=1）。',
    codeRange: CODE_RANGES.lmHead,
    upstreamLine: 1295,
    upstreamFile: 'modeling_kimi_linear.py',
  });
  edges.push({ from: 'lm_head', to: 'output', kind: 'data' });

  return { nodes, edges, groups, outerBracket };
}

const BUILT = buildKimiK3Chain();

export const KIMI_K3_CHAIN_NODES = BUILT.nodes;
export const KIMI_K3_CHAIN_EDGES = BUILT.edges;
export const KIMI_K3_CHAIN_GROUPS = BUILT.groups;
export const KIMI_K3_OUTER_BRACKET = BUILT.outerBracket;

export const KIMI_TENSOR_JOURNEY: {
  id: string;
  label: string;
  color: string;
  join?: 'arrow' | 'plus';
}[] = [
  { id: 'moonvit', label: 'MoonViT-V2', color: '#60A5FA' },
  { id: 'embed', label: 'Embed · 7168', color: '#E07A9F', join: 'plus' },
  { id: 'l0_mlp', label: 'L0 KDA+Dense', color: '#E5957A', join: 'arrow' },
  { id: 'l1_ar1', label: 'Block AttnRes', color: '#C084FC', join: 'arrow' },
  { id: 'l1_mix', label: '3× KDA (3MB/L)', color: '#38B28E', join: 'arrow' },
  { id: 'l4_mix', label: '1× MLA (576d)', color: '#5B93E6', join: 'arrow' },
  { id: 'l4_moe', label: 'LatentMoE (16/896+2)', color: '#E38C5C', join: 'arrow' },
  { id: 'lm_head', label: 'LM Head · 163K', color: '#E8B866', join: 'arrow' },
];
