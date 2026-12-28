import { Suspense, lazy, useState } from 'react';
import {
  Box,
  RotateCcw,
  X,
  ArrowRight,
  Scale,
  Code2,
  HardDrive,
} from 'lucide-react';
import { QWEN35_CHAIN_NODES, TENSOR_JOURNEY } from '../data/qwen35Chain';
import { QwenCodeSidebar } from './three/QwenCodeSidebar';
import type { KvSimPreset } from './three/QwenChain3D';

const QwenChain3D = lazy(() => import('./three/QwenChain3D'));

const KV_PRESET_INFO: Record<
  Exclude<KvSimPreset, 'auto'>,
  { label: string; gqaGB: string; totalGB: string }
> = {
  '4K': { label: '4K', gqaGB: '0.12 GB', totalGB: '0.21 GB' },
  '64K': { label: '64K', gqaGB: '1.92 GB', totalGB: '2.01 GB' },
  '256K': { label: '256K', gqaGB: '7.68 GB', totalGB: '7.77 GB' },
  '1M': { label: '1M', gqaGB: '30.72 GB', totalGB: '30.81 GB' },
};

export function ArchitectureLab3D() {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [scaleByParams, setScaleByParams] = useState(false);
  const [showKvSim, setShowKvSim] = useState(false);
  const [kvPreset, setKvPreset] = useState<KvSimPreset>('auto');
  const [autoKvBlocks, setAutoKvBlocks] = useState(1);
  const [showCode, setShowCode] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);

  // Exact Qwen3.5 BF16 single-sequence cache readout (45L GDN = 0.09 GB fixed; 15L GQA = 30 KiB/token)
  const kvReadout =
    kvPreset === 'auto'
      ? {
          tokens: `${Math.round((autoKvBlocks / 16) * 1024)}K`,
          gqaGB: `${((autoKvBlocks / 16) * 30.72).toFixed(2)} GB`,
        }
      : {
          tokens: kvPreset,
          gqaGB: KV_PRESET_INFO[kvPreset].gqaGB,
        };

  const selectedNode = selectedId
    ? QWEN35_CHAIN_NODES.find((n) => n.id === selectedId) ?? null
    : null;

  return (
    <section
      id="lab-3d"
      className="py-16 sm:py-24 border-b border-white/[0.06] relative"
    >
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        {/* Clean Section Heading */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-6">
          <div>
            <div className="font-mono text-[11px] tracking-[0.16em] uppercase text-[#52C79A] mb-2 flex items-center gap-2">
              <Box className="w-3.5 h-3.5" />
              <span>3D Architecture View</span>
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[#F4F1EA]">
              Qwen3.5-397B-A17B 3D 结构图
            </h2>
          </div>

          {/* Model Tabs */}
          <div className="inline-flex items-center gap-1.5 p-1 rounded-xl bg-[#0D0F13] border border-white/[0.08] self-start">
            <button
              type="button"
              className="px-3 py-1.5 rounded-lg bg-[#52C79A]/18 border border-[#52C79A]/45 text-[12px] font-mono text-[#F4F1EA] flex items-center gap-1.5"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#52C79A]" />
              Qwen3.5 (397B-A17B)
            </button>
            <span className="px-2.5 py-1.5 rounded-lg text-[11.5px] font-mono text-[#5E6570] cursor-not-allowed">
              DeepSeek-V3
            </span>
            <span className="px-2.5 py-1.5 rounded-lg text-[11.5px] font-mono text-[#5E6570] cursor-not-allowed">
              MiMo-V2-Flash
            </span>
          </div>
        </div>

        {/* Full-Width Minimal 3D Card */}
        <div className="linear-card rounded-2xl overflow-hidden relative">
          {/* Minimal Top Bar */}
          <div className="px-4 sm:px-5 py-3 border-b border-white/[0.06] bg-[#0B0D12] flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1 font-mono text-[11px]">
              <span className="text-[#F4F1EA] font-medium">
                ↓ 3:1 重复 × 15 次（共 60 层）
              </span>
              <span className="text-[#5E6570]">·</span>
              <span className="text-[#9399A2]">
                397B 总参 / 17B 激活 · 左键旋转 · 右键平移 · 滚轮缩放
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              {/* Toggleable Read-Only PyTorch Code Sidebar (Model Atlas style) */}
              <button
                type="button"
                onClick={() => setShowCode((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md font-mono text-[11px] border transition-all cursor-pointer ${
                  showCode
                    ? 'bg-[#D97757]/20 border-[#D97757]/55 text-[#F4F1EA]'
                    : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                }`}
                title="展开/收起只读 PyTorch 模型定义代码侧边栏"
              >
                <Code2 className="w-3 h-3" />
                <span>{showCode ? '隐藏代码' : '查看代码'}</span>
              </button>

              {/* Right-Side KV Cache & O(1) State Simulator Toggle */}
              <button
                type="button"
                onClick={() => setShowKvSim((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md font-mono text-[11px] border transition-all cursor-pointer ${
                  showKvSim
                    ? 'bg-[#7EA8E8]/20 border-[#7EA8E8]/55 text-[#F4F1EA]'
                    : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                }`}
                title="在右侧开启 GDN O(1) 状态 vs GQA O(N) KV Cache 3D 动态模拟"
              >
                <HardDrive className="w-3 h-3" />
                <span>KV 模拟</span>
              </button>

              {/* Optional V ∝ P & Param Labels Toggle (Default OFF for sleek balanced look) */}
              <button
                type="button"
                onClick={() => setScaleByParams((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md font-mono text-[11px] border transition-all cursor-pointer ${
                  scaleByParams
                    ? 'bg-[#E38C5C]/20 border-[#E38C5C]/55 text-[#F4F1EA]'
                    : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                }`}
                title="按真实参数量比例缩放方块体积并标注参数量"
              >
                <Scale className="w-3 h-3" />
                <span>参数比例</span>
              </button>

              <button
                type="button"
                onClick={() => setResetSignal((n) => n + 1)}
                className="p-1.5 rounded-md bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA] cursor-pointer"
                title="重置视角"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Optional Left Read-Only Code Sidebar + Right 3D Viewport */}
          <div className="flex flex-col lg:flex-row">
            {showCode && (
              <QwenCodeSidebar
                selectedNode={selectedNode}
                onSelectNode={setSelectedId}
                onClose={() => setShowCode(false)}
              />
            )}

            <div className="relative flex-1 min-w-0">
              <Suspense
                fallback={
                  <div className="h-[580px] sm:h-[640px] flex items-center justify-center font-mono text-[12px] text-[#9399A2]">
                    正在加载 3D 结构图...
                  </div>
                }
              >
                <QwenChain3D
                  selectedId={selectedId}
                  onSelect={setSelectedId}
                  scaleByParams={scaleByParams}
                  showKvSim={showKvSim}
                  kvPreset={kvPreset}
                  onAutoKvStep={setAutoKvBlocks}
                  resetSignal={resetSignal}
                />
              </Suspense>

              {/* Compact Bottom-Left KV Simulation Control Pill (Form 3: Auto Decode + 4K/64K/256K/1M Presets) */}
              {showKvSim && (
                <div className="absolute bottom-3.5 left-3.5 z-20 rounded-xl bg-[#0A0D13]/92 border border-white/[0.12] px-3 py-2 shadow-[0_10px_28px_rgba(0,0,0,0.7)] flex flex-wrap items-center gap-2.5 font-mono text-[10.5px]">
                  <div className="inline-flex items-center rounded-md bg-[#06080B] p-0.5 border border-white/[0.08]">
                    {(['auto', '4K', '64K', '256K', '1M'] as const).map((p) => {
                      const active = kvPreset === p;
                      return (
                        <button
                          key={p}
                          type="button"
                          onClick={() => setKvPreset(p)}
                          className={`px-2 py-0.5 rounded transition-all cursor-pointer ${
                            active
                              ? 'bg-[#7EA8E8]/25 text-[#F4F1EA] border border-[#7EA8E8]/50'
                              : 'text-[#9399A2] hover:text-[#F4F1EA]'
                          }`}
                        >
                          {p === 'auto' ? '自动 Decode' : p}
                        </button>
                      );
                    })}
                  </div>
                  <div className="flex items-center gap-2 text-[10px] tabular-nums">
                    <span className="px-1.5 py-0.5 rounded bg-white/[0.06] border border-white/[0.1] text-[#C8CDD5]">
                      BF16 · B=1
                    </span>
                    <span className="text-[#52C79A]">45L GDN: 0.09 GB (恒定)</span>
                    <span className="text-[#5E6570]">·</span>
                    <span className="text-[#7EA8E8]">
                      15L GQA @{kvReadout.tokens}: {kvReadout.gqaGB}
                    </span>
                  </div>
                </div>
              )}

              {/* Compact Floating Inspector Card (ONLY when clicked) */}
              {selectedNode && (
                <div className="absolute bottom-4 right-4 left-4 sm:left-auto sm:w-[370px] rounded-xl bg-[#0B0E14]/95 border border-white/[0.16] p-4 shadow-[0_14px_38px_rgba(0,0,0,0.78)] z-30">
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: selectedNode.color }}
                      />
                      <span className="text-[13.5px] font-medium text-[#F4F1EA] truncate">
                        {selectedNode.title}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setSelectedId(null)}
                      className="p-0.5 text-[#5E6570] hover:text-[#F4F1EA] cursor-pointer"
                      aria-label="关闭详情"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>

                  <div className="mt-2.5 grid grid-cols-1 gap-1.5 font-mono text-[10.5px]">
                    <div className="px-2.5 py-1.5 rounded bg-white/[0.03] border border-white/[0.06] flex items-center justify-between gap-2">
                      <span className="text-[#5E6570] shrink-0">输出张量</span>
                      <span className="text-[#F4F1EA] truncate">{selectedNode.outShape}</span>
                    </div>
                    <div className="px-2.5 py-1.5 rounded bg-white/[0.03] border border-white/[0.06] flex items-center justify-between gap-2">
                      <span className="text-[#5E6570] shrink-0">参数规模</span>
                      <span className="text-[#F4F1EA]">{selectedNode.paramsText}</span>
                    </div>
                  </div>

                  <p className="mt-2.5 text-[12px] leading-relaxed text-[#9399A2]">
                    {selectedNode.summary}
                  </p>

                  {!showCode && (
                    <button
                      type="button"
                      onClick={() => setShowCode(true)}
                      className="mt-2.5 inline-flex items-center gap-1.5 font-mono text-[10.5px] text-[#D97757] hover:text-[#E5957A] cursor-pointer"
                    >
                      <Code2 className="w-3 h-3" />
                      <span>在代码侧边栏查看定义 (L{selectedNode.codeRange[0]}–L{selectedNode.codeRange[1]})</span>
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Slim Bottom Tensor Journey Bar */}
          <div className="px-4 sm:px-5 py-2.5 border-t border-white/[0.06] bg-[#090B0F] flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10.5px]">
              <span className="text-[#5E6570] mr-1">张量旅程</span>
              {TENSOR_JOURNEY.map((stop, idx) => {
                const active = selectedId === stop.nodeId;
                return (
                  <div key={stop.nodeId} className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedId(active ? null : stop.nodeId)
                      }
                      className={`px-2 py-0.5 rounded border transition-all cursor-pointer ${
                        active
                          ? 'bg-white/[0.12] border-white/30 text-[#F4F1EA]'
                          : 'bg-white/[0.025] border-white/[0.07] text-[#9399A2] hover:text-[#F4F1EA]'
                      }`}
                    >
                      <span style={{ color: active ? '#F4F1EA' : stop.color }}>
                        {stop.label}
                      </span>
                    </button>
                    {idx < TENSOR_JOURNEY.length - 1 && (
                      <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                    )}
                  </div>
                );
              })}
            </div>

            <div className="hidden xl:flex items-center gap-3 font-mono text-[10px] text-[#5E6570]">
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-xs bg-[#52C79A]" /> 3× GDN
              </span>
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-xs bg-[#7EA8E8]" /> 1× GQA
              </span>
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-xs bg-[#E38C5C]" /> 512E MoE
              </span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
