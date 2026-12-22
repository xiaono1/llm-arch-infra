import { useMemo, useState } from 'react';
import { SlidersHorizontal, Info } from 'lucide-react';

const CONTEXT_STEPS = [
  { label: '4K', tokens: 4096 },
  { label: '16K', tokens: 16384 },
  { label: '32K', tokens: 32768 },
  { label: '64K', tokens: 65536 },
  { label: '128K', tokens: 131072 },
  { label: '256K', tokens: 262144 },
  { label: '512K', tokens: 524288 },
  { label: '1M', tokens: 1048576 },
];

// Normalized flagship 64-layer backbone (n_heads=64, d_head=128) for strict apples-to-apples comparison
const NUM_LAYERS = 64;
const N_HEADS = 64;
const D_HEAD = 128;
const GQA_KV_HEADS = 8;
const MLA_LATENT_DIM = 512 + 64; // d_c (512) + decoupled RoPE k_R (64)
const SWA_WINDOW = 128; // Xiaomi MiMo-V2-Flash aggressive 128-token local window
const H100_BW_GB_S = 3350; // 3.35 TB/s HBM3 bandwidth

interface ArchCurve {
  id: string;
  name: string;
  shortName: string;
  models: string;
  color: string;
  dashed?: boolean;
  computeGB: (seqLen: number, batch: number, bytesPerElem: number) => number;
}

const ARCH_CURVES: ArchCurve[] = [
  {
    id: 'mha',
    name: 'MHA (标准多头)',
    shortName: 'MHA',
    models: 'GPT-3 / LLaMA-1',
    color: '#6C7380',
    dashed: true,
    computeGB: (s, b, bytes) =>
      (2 * NUM_LAYERS * N_HEADS * D_HEAD * s * b * bytes) / 1e9,
  },
  {
    id: 'gqa',
    name: 'GQA (8 KV Heads)',
    shortName: 'GQA-8',
    models: 'LLaMA 3 · Qwen2.5 · GLM-4',
    color: '#6B9BD2',
    computeGB: (s, b, bytes) =>
      (2 * NUM_LAYERS * GQA_KV_HEADS * D_HEAD * s * b * bytes) / 1e9,
  },
  {
    id: 'mla',
    name: 'MLA (低秩潜向量)',
    shortName: 'MLA',
    models: 'DeepSeek-V2 / V3 / V3.2',
    color: '#D97757',
    computeGB: (s, b, bytes) =>
      (NUM_LAYERS * MLA_LATENT_DIM * s * b * bytes) / 1e9,
  },
  {
    id: 'hybrid-swa',
    name: 'Hybrid SWA (5:1 窗口)',
    shortName: 'SWA 5:1',
    models: '小米 MiMo-V2-Flash / Pro',
    color: '#DFB06E',
    computeGB: (s, b, bytes) => {
      const globalLayers = NUM_LAYERS / 6;
      const localLayers = NUM_LAYERS - globalLayers;
      const localTokens = Math.min(s, SWA_WINDOW);
      const elems =
        2 * GQA_KV_HEADS * D_HEAD * (globalLayers * s + localLayers * localTokens);
      return (elems * b * bytes) / 1e9;
    },
  },
  {
    id: 'hybrid-linear',
    name: '3:1 Linear + MLA',
    shortName: '3:1 Linear',
    models: 'Kimi Linear · Qwen3.5 思路',
    color: '#6CB894',
    computeGB: (s, b, bytes) => {
      const attnLayers = NUM_LAYERS / 4; // 1/4 MLA full attention
      const linearLayers = NUM_LAYERS - attnLayers; // 3/4 O(1) recurrent state (n_h * d_h * d_h)
      const attnElems = attnLayers * MLA_LATENT_DIM * s;
      // Fixed recurrent state matrix per sequence: 32 heads * 128 * 128
      const stateElems = linearLayers * (32 * D_HEAD * D_HEAD);
      return ((attnElems + stateElems) * b * bytes) / 1e9;
    },
  },
];

function formatGB(gb: number): string {
  if (gb >= 1000) return `${(gb / 1000).toFixed(2)} TB`;
  if (gb >= 100) return `${gb.toFixed(0)} GB`;
  if (gb >= 10) return `${gb.toFixed(1)} GB`;
  return `${gb.toFixed(2)} GB`;
}

export function KvCacheSimulator() {
  const [ctxIdx, setCtxIdx] = useState(4); // default 128K
  const [batchSize, setBatchSize] = useState(8);
  const [precision, setPrecision] = useState<'bf16' | 'fp8'>('bf16');
  const [scaleMode, setScaleMode] = useState<'log' | 'linear'>('log');
  const [showFormula, setShowFormula] = useState(false);

  const bytesPerElem = precision === 'bf16' ? 2 : 1;
  const activeCtx = CONTEXT_STEPS[ctxIdx];

  // Chart geometry
  const W = 720;
  const H = 310;
  const PAD_L = 58;
  const PAD_R = 24;
  const PAD_T = 22;
  const PAD_B = 36;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const { maxY, yTicks, mapY, mapX } = useMemo(() => {
    const mapXFn = (idx: number) =>
      PAD_L + (idx / (CONTEXT_STEPS.length - 1)) * plotW;

    if (scaleMode === 'log') {
      const minLog = -1; // 0.1 GB
      const maxLog = 4; // 10,000 GB (10 TB)
      const ticks = [0.1, 1, 10, 100, 1000, 10000];
      const mapYFn = (valGB: number) => {
        const clamped = Math.max(0.1, Math.min(10000, valGB));
        const ratio = (Math.log10(clamped) - minLog) / (maxLog - minLog);
        return PAD_T + plotH * (1 - ratio);
      };
      return { maxY: 10000, yTicks: ticks, mapY: mapYFn, mapX: mapXFn };
    } else {
      // Linear mode capped nicely around GQA or 320 GB so H100/H200 wall is crystal clear
      const gqaAtSelected = ARCH_CURVES[1].computeGB(
        activeCtx.tokens,
        batchSize,
        bytesPerElem
      );
      const ceiling = Math.max(200, Math.ceil((gqaAtSelected * 1.25) / 50) * 50);
      const step = ceiling / 4;
      const ticks = [0, step, step * 2, step * 3, ceiling];
      const mapYFn = (valGB: number) => {
        // Allow values above ceiling to project above PAD_T so clipPath cuts cleanly without flatlining
        const ratio = valGB / ceiling;
        return PAD_T + plotH * (1 - Math.max(0, ratio));
      };
      return { maxY: ceiling, yTicks: ticks, mapY: mapYFn, mapX: mapXFn };
    }
  }, [scaleMode, activeCtx.tokens, batchSize, bytesPerElem, plotH, plotW]);

  const currentMetrics = useMemo(() => {
    const mhaGB = ARCH_CURVES[0].computeGB(
      activeCtx.tokens,
      batchSize,
      bytesPerElem
    );
    return ARCH_CURVES.map((curve) => {
      const gb = curve.computeGB(activeCtx.tokens, batchSize, bytesPerElem);
      const ratio = mhaGB / Math.max(gb, 0.0001);
      // H100 HBM3 decode KV read time (ms) per step
      const hbmReadMs = (gb / H100_BW_GB_S) * 1000;
      const fitsH100 = gb < 64; // leaving room for weights/activations
      const fitsH200 = gb < 120;
      return {
        ...curve,
        gb,
        ratio,
        hbmReadMs,
        fitsH100,
        fitsH200,
      };
    });
  }, [activeCtx.tokens, batchSize, bytesPerElem]);

  const h100Y = mapY(80);
  const h200Y = mapY(141);
  const tightHwLabels = Math.abs(h100Y - h200Y) < 18;
  const mhaMaxGB = ARCH_CURVES[0].computeGB(
    CONTEXT_STEPS[CONTEXT_STEPS.length - 1].tokens,
    batchSize,
    bytesPerElem
  );
  const mhaOverflowsLinear = scaleMode === 'linear' && mhaMaxGB > maxY;

  return (
    <div className="linear-card rounded-2xl overflow-hidden">
      {/* Top control bar */}
      <div className="px-5 sm:px-6 py-4 border-b border-white/[0.07] bg-white/[0.015] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <SlidersHorizontal className="w-4 h-4 text-[#D97757]" />
          <span className="text-[13px] font-medium text-[#F4F1EA]">
            交互模拟器 · KV Cache 显存占用与 Decode HBM 带宽墙
          </span>
          <span className="hidden sm:inline-block font-mono text-[10px] px-2 py-0.5 rounded bg-white/[0.05] text-[#9399A2]">
            64L · 64H · d_h=128 归一化基准
          </span>
        </div>

        <div className="flex items-center gap-2">
          {/* Precision toggle */}
          <div className="inline-flex rounded-lg bg-[#08090A] p-0.5 border border-white/[0.08]">
            {(['bf16', 'fp8'] as const).map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => setPrecision(p)}
                className={`px-2.5 py-1 rounded-md font-mono text-[11px] uppercase transition-all cursor-pointer ${
                  precision === p
                    ? 'bg-white/[0.12] text-[#F4F1EA]'
                    : 'text-[#5E6570] hover:text-[#9399A2]'
                }`}
              >
                {p}
              </button>
            ))}
          </div>

          {/* Log / Linear toggle */}
          <div className="inline-flex rounded-lg bg-[#08090A] p-0.5 border border-white/[0.08]">
            {(['log', 'linear'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setScaleMode(m)}
                className={`px-2.5 py-1 rounded-md font-mono text-[11px] transition-all cursor-pointer ${
                  scaleMode === m
                    ? 'bg-white/[0.12] text-[#F4F1EA]'
                    : 'text-[#5E6570] hover:text-[#9399A2]'
                }`}
              >
                {m === 'log' ? '对数轴' : '线性轴'}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Sliders row */}
      <div className="px-5 sm:px-6 py-4 grid grid-cols-1 md:grid-cols-2 gap-6 border-b border-white/[0.06] bg-[#0B0D10]/70">
        <div>
          <div className="flex items-center justify-between mb-2">
            <label htmlFor="ctx-slider" className="text-[12px] text-[#9399A2]">
              上下文序列长度 (Context Length S)
            </label>
            <span className="font-mono text-[13px] font-medium text-[#D97757] tabular-nums">
              {activeCtx.label} tokens
            </span>
          </div>
          <input
            id="ctx-slider"
            type="range"
            min={0}
            max={CONTEXT_STEPS.length - 1}
            step={1}
            value={ctxIdx}
            onChange={(e) => setCtxIdx(Number(e.target.value))}
            className="infra-slider"
          />
          <div className="mt-1.5 flex justify-between font-mono text-[10px] text-[#5E6570]">
            {CONTEXT_STEPS.map((step, i) => (
              <button
                key={step.label}
                type="button"
                onClick={() => setCtxIdx(i)}
                className={`cursor-pointer transition-colors ${
                  i === ctxIdx ? 'text-[#F4F1EA]' : 'hover:text-[#9399A2]'
                }`}
              >
                {step.label}
              </button>
            ))}
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between mb-2">
            <label htmlFor="batch-slider" className="text-[12px] text-[#9399A2]">
              并发请求数 (Batch Size B)
            </label>
            <span className="font-mono text-[13px] font-medium text-[#6B9BD2] tabular-nums">
              B = {batchSize}
            </span>
          </div>
          <input
            id="batch-slider"
            type="range"
            min={1}
            max={64}
            step={1}
            value={batchSize}
            onChange={(e) => setBatchSize(Number(e.target.value))}
            className="infra-slider"
          />
          <div className="mt-1.5 flex justify-between font-mono text-[10px] text-[#5E6570]">
            {[1, 8, 16, 32, 64].map((b) => (
              <button
                key={b}
                type="button"
                onClick={() => setBatchSize(b)}
                className={`cursor-pointer transition-colors ${
                  batchSize === b ? 'text-[#F4F1EA]' : 'hover:text-[#9399A2]'
                }`}
              >
                B={b}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Main Chart + Readout Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* SVG Curve Chart */}
        <div className="lg:col-span-7 p-4 sm:p-6 border-b lg:border-b-0 lg:border-r border-white/[0.06] bg-grid-fine">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto overflow-visible select-none"
            role="img"
            aria-label="不同 Attention 架构 KV Cache 显存占用对比曲线"
          >
            <defs>
              <clipPath id="kv-plot-clip">
                <rect x={PAD_L - 2} y={PAD_T - 4} width={plotW + 4} height={plotH + 8} />
              </clipPath>
            </defs>

            {/* Horizontal grid & Y labels */}
            {yTicks.map((tick) => {
              const y = mapY(tick);
              return (
                <g key={tick}>
                  <line
                    x1={PAD_L}
                    y1={y}
                    x2={W - PAD_R}
                    y2={y}
                    stroke="rgba(255,255,255,0.06)"
                  />
                  <text
                    x={PAD_L - 10}
                    y={y + 3.5}
                    textAnchor="end"
                    fill="#5E6570"
                    fontSize="10"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {tick >= 1000
                      ? `${tick / 1000}TB`
                      : tick < 1
                      ? `${tick}G`
                      : `${Math.round(tick)}G`}
                  </text>
                </g>
              );
            })}

            {/* H100 80GB & H200 141GB hardware ceiling lines (placed left-aligned with dark backdrop to avoid right-side curve collisions) */}
            {80 <= maxY && (
              <g>
                <line
                  x1={PAD_L}
                  y1={h100Y}
                  x2={W - PAD_R}
                  y2={h100Y}
                  stroke="#E05D5D"
                  strokeWidth="1"
                  strokeDasharray="4 4"
                  strokeOpacity="0.65"
                />
                <rect
                  x={PAD_L + 6}
                  y={tightHwLabels ? h100Y + 3 : h100Y - 15}
                  width="136"
                  height="13"
                  rx="3"
                  fill="rgba(8, 9, 10, 0.86)"
                />
                <text
                  x={PAD_L + 10}
                  y={tightHwLabels ? h100Y + 12.5 : h100Y - 5.5}
                  textAnchor="start"
                  fill="#E07A7A"
                  fontSize="9.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  H100 80GB HBM3 上限
                </text>
              </g>
            )}

            {141 <= maxY && (
              <g>
                <line
                  x1={PAD_L}
                  y1={h200Y}
                  x2={W - PAD_R}
                  y2={h200Y}
                  stroke="#6B9BD2"
                  strokeWidth="1"
                  strokeDasharray="4 4"
                  strokeOpacity="0.55"
                />
                <rect
                  x={PAD_L + 6}
                  y={h200Y - 15}
                  width="126"
                  height="13"
                  rx="3"
                  fill="rgba(8, 9, 10, 0.86)"
                />
                <text
                  x={PAD_L + 10}
                  y={h200Y - 5.5}
                  textAnchor="start"
                  fill="#89B4E6"
                  fontSize="9.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  H200 141GB HBM3e
                </text>
              </g>
            )}

            {mhaOverflowsLinear && (
              <g>
                <rect
                  x={W - PAD_R - 178}
                  y={PAD_T + 2}
                  width="174"
                  height="16"
                  rx="4"
                  fill="rgba(8, 9, 10, 0.88)"
                  stroke="rgba(255,255,255,0.12)"
                />
                <text
                  x={W - PAD_R - 9}
                  y={PAD_T + 13}
                  textAnchor="end"
                  fill="#9399A2"
                  fontSize="9.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  MHA ↗ 冲破纵轴量程 (见右侧)
                </text>
              </g>
            )}

            {/* Selected vertical cursor */}
            <line
              x1={mapX(ctxIdx)}
              y1={PAD_T}
              x2={mapX(ctxIdx)}
              y2={H - PAD_B}
              stroke="rgba(217,119,87,0.45)"
              strokeWidth="1"
              strokeDasharray="2 3"
            />

            {/* Curves */}
            <g clipPath="url(#kv-plot-clip)">
              {ARCH_CURVES.map((curve) => {
                const pts = CONTEXT_STEPS.map((step, i) => {
                  const gb = curve.computeGB(step.tokens, batchSize, bytesPerElem);
                  return `${mapX(i)},${mapY(gb)}`;
                }).join(' ');

                const activeGB = curve.computeGB(
                  activeCtx.tokens,
                  batchSize,
                  bytesPerElem
                );
                const cx = mapX(ctxIdx);
                const cy = mapY(activeGB);
                const visibleDot = cy >= PAD_T - 2;

                return (
                  <g key={curve.id}>
                    <polyline
                      fill="none"
                      stroke={curve.color}
                      strokeWidth={curve.dashed ? 1.5 : 2.3}
                      strokeDasharray={curve.dashed ? '5 4' : undefined}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      points={pts}
                      opacity={curve.dashed ? 0.65 : 0.95}
                    />
                    {visibleDot && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={curve.dashed ? 3.5 : 4.5}
                        fill="#08090A"
                        stroke={curve.color}
                        strokeWidth="2.2"
                      />
                    )}
                  </g>
                );
              })}
            </g>

            {/* X-axis ticks */}
            {CONTEXT_STEPS.map((step, i) => (
              <text
                key={step.label}
                x={mapX(i)}
                y={H - 12}
                textAnchor="middle"
                fill={i === ctxIdx ? '#F4F1EA' : '#5E6570'}
                fontSize="10"
                fontWeight={i === ctxIdx ? '600' : '400'}
                fontFamily="JetBrains Mono, monospace"
              >
                {step.label}
              </text>
            ))}
          </svg>
        </div>

        {/* Right live metrics table */}
        <div className="lg:col-span-5 p-5 sm:p-6 flex flex-col justify-between bg-[#0B0D10]/40">
          <div>
            <div className="flex items-center justify-between mb-3.5">
              <span className="font-mono text-[11px] uppercase tracking-wider text-[#9399A2]">
                实时指标 @ {activeCtx.label} · B={batchSize} · {precision.toUpperCase()}
              </span>
            </div>

            <div className="space-y-2.5">
              {currentMetrics.map((m) => (
                <div
                  key={m.id}
                  className="p-3 rounded-xl bg-white/[0.025] border border-white/[0.06] flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: m.color }}
                      />
                      <span className="text-[12.5px] font-medium text-[#F4F1EA] truncate">
                        {m.name}
                      </span>
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-[#5E6570] truncate">
                      {m.models}
                    </div>
                  </div>

                  <div className="text-right shrink-0">
                    <div className="font-mono text-[13px] font-medium text-[#F4F1EA] tabular-nums">
                      {formatGB(m.gb)}
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] tabular-nums flex items-center justify-end gap-1.5">
                      <span style={{ color: m.color }}>
                        {m.id === 'mha' ? '1.0× 基线' : `${m.ratio.toFixed(1)}× 压缩`}
                      </span>
                      <span className="text-[#5E6570]">·</span>
                      <span className="text-[#9399A2]">
                        {m.hbmReadMs >= 100
                          ? `${m.hbmReadMs.toFixed(0)}ms`
                          : `${m.hbmReadMs.toFixed(2)}ms`}
                      </span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 pt-3.5 border-t border-white/[0.06]">
            <button
              type="button"
              onClick={() => setShowFormula((v) => !v)}
              className="flex items-center gap-1.5 font-mono text-[11px] text-[#9399A2] hover:text-[#F4F1EA] transition-colors cursor-pointer"
            >
              <Info className="w-3.5 h-3.5 text-[#D97757]" />
              <span>{showFormula ? '收起估算公式与硬件假设' : '查看估算公式与硬件假设'}</span>
            </button>
            {showFormula && (
              <div className="mt-2.5 p-3 rounded-lg bg-[#08090A] border border-white/[0.06] font-mono text-[10.5px] leading-relaxed text-[#9399A2] space-y-1">
                <div>· MHA: 2 × L × 64 × 128 × S × B × bytes</div>
                <div>· GQA-8: 2 × L × 8 × 128 × S × B × bytes (8× 压缩)</div>
                <div>· MLA: L × (512 + 64) × S × B × bytes (潜向量 + RoPE)</div>
                <div>· SWA 5:1 (MiMo): (L/6)·S + (5L/6)·min(S, 128) (基于 GQA-8)</div>
                <div>· 3:1 Linear+MLA: (L/4) MLA KV + (3L/4) O(1) 递归状态</div>
                <div className="text-[#6B9BD2] pt-1">
                  · Decode 耗时 = KV 字节数 ÷ 3.35 TB/s (单卡 H100 HBM3 理论下限)
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
