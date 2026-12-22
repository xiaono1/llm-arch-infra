import { useMemo, useState } from 'react';
import { Gauge, Check } from 'lucide-react';

// H100 SXM5 physical ceilings
const H100_BW = 3.35; // TB/s
const H100_BF16_PEAK = 989; // TFLOPS
const H100_FP8_PEAK = 1979; // TFLOPS

export function RooflineVisualizer() {
  const [useFp8, setUseFp8] = useState(true);
  const [useKvCompress, setUseKvCompress] = useState(true);
  const [useMtp, setUseMtp] = useState(true);

  const W = 680;
  const H = 310;
  const PAD_L = 56;
  const PAD_R = 26;
  const PAD_T = 26;
  const PAD_B = 40;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  // Log-log domain: OI in [4, 2048] FLOPs/Byte, Perf in [10, 3000] TFLOPS
  const minLogX = Math.log10(4);
  const maxLogX = Math.log10(2048);
  const minLogY = Math.log10(10);
  const maxLogY = Math.log10(3000);

  const mapX = (oi: number) =>
    PAD_L +
    ((Math.log10(Math.max(4, Math.min(2048, oi))) - minLogX) /
      (maxLogX - minLogX)) *
      plotW;

  const mapY = (tflops: number) =>
    PAD_T +
    (1 -
      (Math.log10(Math.max(10, Math.min(3000, tflops))) - minLogY) /
        (maxLogY - minLogY)) *
      plotH;

  // Calculate operating point progression
  const { baseOI, basePerf, curOI, curPerf, ceiling, speedup, regime } =
    useMemo(() => {
      // Baseline: BF16 Decode at moderate Batch=16 with standard GQA KV -> OI ~ 14 FLOPs/Byte
      const bOI = 14;
      const bPerf = Math.min(H100_BF16_PEAK, H100_BW * bOI);

      let oi = bOI;
      if (useFp8) oi *= 1.95; // weight & KV bytes halved
      if (useKvCompress) oi *= 2.4; // MLA/Hybrid frees HBM -> allows ~2.4x effective batch concurrency
      if (useMtp) oi *= 3.2; // 3-layer MTP verifies ~3.6 tokens per weight load (MiMo / DeepSeek)

      const activePeak = useFp8 ? H100_FP8_PEAK : H100_BF16_PEAK;
      const perf = Math.min(activePeak, H100_BW * oi);
      const ridge = activePeak / H100_BW;

      let stateLabel = '严重受限于显存带宽 (Memory-Bound)';
      if (oi >= ridge * 0.85) {
        stateLabel = '逼近/进入算力屋顶区 (Compute-Bound)';
      } else if (oi >= ridge * 0.35) {
        stateLabel = '带宽压力显著缓解 (Transition Zone)';
      }

      return {
        baseOI: bOI,
        basePerf: bPerf,
        curOI: oi,
        curPerf: perf,
        ceiling: activePeak,
        speedup: perf / bPerf,
        regime: stateLabel,
      };
    }, [useFp8, useKvCompress, useMtp]);

  const bf16Ridge = H100_BF16_PEAK / H100_BW; // ~295.2
  const fp8Ridge = H100_FP8_PEAK / H100_BW; // ~590.7

  const bf16Line = `${mapX(4)},${mapY(4 * H100_BW)} ${mapX(bf16Ridge)},${mapY(
    H100_BF16_PEAK
  )} ${mapX(2048)},${mapY(H100_BF16_PEAK)}`;

  const fp8Line = `${mapX(4)},${mapY(4 * H100_BW)} ${mapX(fp8Ridge)},${mapY(
    H100_FP8_PEAK
  )} ${mapX(2048)},${mapY(H100_FP8_PEAK)}`;

  const xTicks = [4, 16, 64, 256, 1024];
  const yTicks = [10, 50, 200, 1000, 2000];

  const toggles = [
    {
      id: 'fp8',
      active: useFp8,
      onToggle: () => setUseFp8((v) => !v),
      title: 'Tile/Block-wise FP8 量化',
      impact: '搬运字节 ÷ 2 · 解锁 1979 TFLOPS 屋顶',
      color: '#6B9BD2',
    },
    {
      id: 'kv',
      active: useKvCompress,
      onToggle: () => setUseKvCompress((v) => !v),
      title: 'MLA / Hybrid KV 压缩扩容 Batch',
      impact: '单卡并发翻倍 · 摊薄权重 HBM 读取',
      color: '#D97757',
    },
    {
      id: 'mtp',
      active: useMtp,
      onToggle: () => setUseMtp((v) => !v),
      title: '3-Layer MTP 投机解码验证',
      impact: '单次权重读取验证 ~3.6 Tokens · 算术强度 ×3.2',
      color: '#6CB894',
    },
  ];

  return (
    <div className="linear-card rounded-2xl overflow-hidden">
      <div className="px-5 sm:px-6 py-4 border-b border-white/[0.07] bg-white/[0.015] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <Gauge className="w-4 h-4 text-[#6CB894]" />
          <span className="text-[13px] font-medium text-[#F4F1EA]">
            交互 Roofline 分析 · 架构优化如何把 Decode 推向 Tensor Core 算力屋顶
          </span>
        </div>
        <span className="font-mono text-[10.5px] text-[#9399A2]">
          参考硬件: NVIDIA H100 SXM5 (3.35 TB/s)
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* Left SVG Roofline */}
        <div className="lg:col-span-7 p-4 sm:p-6 border-b lg:border-b-0 lg:border-r border-white/[0.06] bg-grid-fine">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto overflow-visible select-none"
            role="img"
            aria-label="H100 Roofline 算术强度演进图"
          >
            {/* Grid */}
            {yTicks.map((t) => (
              <g key={t}>
                <line
                  x1={PAD_L}
                  y1={mapY(t)}
                  x2={W - PAD_R}
                  y2={mapY(t)}
                  stroke="rgba(255,255,255,0.06)"
                />
                <text
                  x={PAD_L - 8}
                  y={mapY(t) + 3.5}
                  textAnchor="end"
                  fill="#5E6570"
                  fontSize="9.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {t}T
                </text>
              </g>
            ))}

            {xTicks.map((t) => (
              <g key={t}>
                <line
                  x1={mapX(t)}
                  y1={PAD_T}
                  x2={mapX(t)}
                  y2={H - PAD_B}
                  stroke="rgba(255,255,255,0.04)"
                />
                <text
                  x={mapX(t)}
                  y={H - 16}
                  textAnchor="middle"
                  fill="#5E6570"
                  fontSize="9.5"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {t}
                </text>
              </g>
            ))}

            <text
              x={PAD_L + plotW / 2}
              y={H - 2}
              textAnchor="middle"
              fill="#9399A2"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              Arithmetic Intensity (FLOPs / Byte, Log Scale)
            </text>

            {/* BF16 Roofline */}
            <polyline
              fill="none"
              stroke="#6B9BD2"
              strokeWidth="1.8"
              strokeOpacity={useFp8 ? 0.45 : 0.95}
              points={bf16Line}
            />
            <text
              x={W - PAD_R - 4}
              y={mapY(H100_BF16_PEAK) - 6}
              textAnchor="end"
              fill="#6B9BD2"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
              opacity={useFp8 ? 0.65 : 1}
            >
              BF16 Peak: 989 TFLOPS
            </text>

            {/* FP8 Roofline */}
            <polyline
              fill="none"
              stroke="#6CB894"
              strokeWidth={useFp8 ? 2.2 : 1.3}
              strokeDasharray={useFp8 ? undefined : '4 4'}
              strokeOpacity={useFp8 ? 0.95 : 0.38}
              points={fp8Line}
            />
            <text
              x={W - PAD_R - 4}
              y={mapY(H100_FP8_PEAK) - 6}
              textAnchor="end"
              fill="#6CB894"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
              opacity={useFp8 ? 1 : 0.45}
            >
              FP8 Peak: 1979 TFLOPS
            </text>

            {/* Bandwidth slope label */}
            <text
              x={mapX(24)}
              y={mapY(24 * H100_BW) - 10}
              fill="#9399A2"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
              transform={`rotate(-26 ${mapX(24)} ${mapY(24 * H100_BW) - 10})`}
            >
              HBM3 Slope: 3.35 TB/s
            </text>

            {/* Movement vector from Baseline to Optimized */}
            <line
              x1={mapX(baseOI)}
              y1={mapY(basePerf)}
              x2={mapX(curOI)}
              y2={mapY(curPerf)}
              stroke="#D97757"
              strokeWidth="1.8"
              strokeDasharray="3 3"
              opacity="0.8"
            />

            {/* Baseline point */}
            <circle
              cx={mapX(baseOI)}
              cy={mapY(basePerf)}
              r="5"
              fill="#08090A"
              stroke="#9399A2"
              strokeWidth="2"
            />
            <text
              x={mapX(baseOI) + 8}
              y={mapY(basePerf) + 14}
              fill="#9399A2"
              fontSize="9.5"
              fontFamily="JetBrains Mono, monospace"
            >
              Dense BF16 基线
            </text>

            {/* Active Optimized point */}
            <circle
              cx={mapX(curOI)}
              cy={mapY(curPerf)}
              r="11"
              fill="rgba(217, 119, 87, 0.22)"
            />
            <circle
              cx={mapX(curOI)}
              cy={mapY(curPerf)}
              r="5.5"
              fill="#D97757"
              stroke="#F4F1EA"
              strokeWidth="1.8"
            />
            <text
              x={Math.min(W - PAD_R - 86, mapX(curOI) + 12)}
              y={mapY(curPerf) + 4}
              fill="#F4F1EA"
              fontSize="10.5"
              fontWeight="600"
              fontFamily="JetBrains Mono, monospace"
            >
              当前工作点
            </text>
          </svg>
        </div>

        {/* Right Interactive Stack Controls */}
        <div className="lg:col-span-5 p-5 sm:p-6 flex flex-col justify-between bg-[#0B0D10]/45">
          <div>
            <div className="font-mono text-[11px] uppercase tracking-wider text-[#9399A2] mb-3">
              勾选叠加软硬协同优化栈
            </div>
            <div className="space-y-2.5">
              {toggles.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={t.onToggle}
                  className={`w-full text-left p-3.5 rounded-xl border transition-all cursor-pointer flex items-start gap-3 ${
                    t.active
                      ? 'bg-[#15181F] border-white/[0.18]'
                      : 'bg-white/[0.02] border-white/[0.06] opacity-65 hover:opacity-100'
                  }`}
                >
                  <span
                    className="mt-0.5 w-4 h-4 rounded flex items-center justify-center shrink-0 border transition-colors"
                    style={{
                      backgroundColor: t.active ? t.color : 'transparent',
                      borderColor: t.active ? t.color : 'rgba(255,255,255,0.2)',
                    }}
                  >
                    {t.active && <Check className="w-3 h-3 text-[#08090A] stroke-[3]" />}
                  </span>
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[#F4F1EA]">
                      {t.title}
                    </div>
                    <div className="mt-0.5 font-mono text-[10.5px] text-[#9399A2]">
                      {t.impact}
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* Live Readout */}
          <div className="mt-5 pt-4 border-t border-white/[0.07] space-y-3">
            <div className="grid grid-cols-3 gap-2.5">
              <div className="p-2.5 rounded-lg bg-[#08090A] border border-white/[0.06]">
                <div className="font-mono text-[9.5px] text-[#5E6570]">算术强度</div>
                <div className="mt-0.5 font-mono text-[14px] text-[#F4F1EA] tabular-nums">
                  {curOI.toFixed(0)} <span className="text-[10px] text-[#5E6570]">Op/B</span>
                </div>
              </div>
              <div className="p-2.5 rounded-lg bg-[#08090A] border border-white/[0.06]">
                <div className="font-mono text-[9.5px] text-[#5E6570]">有效算力</div>
                <div className="mt-0.5 font-mono text-[14px] text-[#6CB894] tabular-nums">
                  {curPerf.toFixed(0)}{' '}
                  <span className="text-[10px] text-[#5E6570]">/{ceiling}T</span>
                </div>
              </div>
              <div className="p-2.5 rounded-lg bg-[#08090A] border border-white/[0.06]">
                <div className="font-mono text-[9.5px] text-[#5E6570]">理论加速</div>
                <div className="mt-0.5 font-mono text-[14px] text-[#D97757] tabular-nums">
                  {speedup.toFixed(1)}×
                </div>
              </div>
            </div>
            <div className="font-mono text-[11px] text-[#9399A2]">
              瓶颈状态：<span className="text-[#F4F1EA]">{regime}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
