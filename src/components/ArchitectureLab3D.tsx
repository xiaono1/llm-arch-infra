import { Suspense, lazy, useState } from 'react';
import {
  Box,
  Focus,
  Play,
  Pause,
  RotateCcw,
  X,
  ArrowRight,
} from 'lucide-react';
import { QWEN35_NODES, TENSOR_JOURNEY } from './three/QwenSerpentine3D';

const QwenSerpentine3D = lazy(() => import('./three/QwenSerpentine3D'));

export function ArchitectureLab3D() {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [traceMode, setTraceMode] = useState(false);
  const [isPlaying, setIsPlaying] = useState(true);
  const [resetSignal, setResetSignal] = useState(0);

  const selectedNode = selectedId
    ? QWEN35_NODES.find((n) => n.id === selectedId) ?? null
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

        {/* Full-Width Minimal 3D Card (Model Atlas serene aesthetic) */}
        <div className="linear-card rounded-2xl overflow-hidden relative">
          {/* Minimal Top Bar */}
          <div className="px-4 sm:px-5 py-3 border-b border-white/[0.06] bg-[#0B0D12] flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px]">
              <span className="text-[#F4F1EA] font-medium">
                60 层 = 15 × (3 GDN + 1 Full Attn)
              </span>
              <span className="text-[#5E6570]">·</span>
              <span className="text-[#9399A2]">397B 总参 / 17B 激活 (4.3%)</span>
              <span className="hidden sm:inline text-[#5E6570]">·</span>
              <span className="hidden sm:inline text-[#5E6570]">
                左键拖拽旋转 · 滚轮缩放 · 点击模块看张量维度
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setTraceMode((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md font-mono text-[11px] border transition-all cursor-pointer ${
                  traceMode
                    ? 'bg-[#D97757]/20 border-[#D97757]/50 text-[#F4F1EA]'
                    : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                }`}
              >
                <Focus className="w-3 h-3" />
                <span>Trace</span>
              </button>
              <button
                type="button"
                onClick={() => setIsPlaying((v) => !v)}
                className="p-1.5 rounded-md bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA] cursor-pointer"
                title={isPlaying ? '暂停粒子流' : '播放粒子流'}
              >
                {isPlaying ? (
                  <Pause className="w-3.5 h-3.5 text-[#52C79A]" />
                ) : (
                  <Play className="w-3.5 h-3.5 text-[#D97757]" />
                )}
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

          {/* Full-Width 3D Viewport */}
          <div className="relative">
            <Suspense
              fallback={
                <div className="h-[480px] sm:h-[540px] flex items-center justify-center font-mono text-[12px] text-[#9399A2]">
                  正在加载 3D 结构图...
                </div>
              }
            >
              <QwenSerpentine3D
                selectedId={selectedId}
                onSelect={setSelectedId}
                traceMode={traceMode}
                isPlaying={isPlaying}
                resetSignal={resetSignal}
              />
            </Suspense>

            {/* Floating Compact Node Inspector (ONLY appears when user clicks a 3D slab!) */}
            {selectedNode && (
              <div className="absolute bottom-4 right-4 left-4 sm:left-auto sm:w-[370px] rounded-xl bg-[#0B0E14]/92 backdrop-blur-md border border-white/[0.15] p-4 shadow-[0_14px_38px_rgba(0,0,0,0.75)] z-30">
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

                <div className="mt-2.5 grid grid-cols-2 gap-2 font-mono text-[10.5px]">
                  <div className="px-2 py-1.5 rounded bg-white/[0.03] border border-white/[0.06]">
                    <div className="text-[#5E6570] text-[9.5px]">Input → Output</div>
                    <div className="text-[#F4F1EA] mt-0.5 truncate" title={`${selectedNode.inShape} → ${selectedNode.outShape}`}>
                      {selectedNode.outShape}
                    </div>
                  </div>
                  <div className="px-2 py-1.5 rounded bg-white/[0.03] border border-white/[0.06]">
                    <div className="text-[#5E6570] text-[9.5px]">参数规模</div>
                    <div className="text-[#F4F1EA] mt-0.5 truncate">
                      {selectedNode.params}
                    </div>
                  </div>
                </div>

                <p className="mt-2.5 text-[12px] leading-relaxed text-[#9399A2]">
                  {selectedNode.summary}
                </p>
              </div>
            )}
          </div>

          {/* Slim Bottom Tensor Journey Bar (Model Atlas signature) */}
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
                <span className="w-2 h-2 rounded-xs bg-[#52C79A]" /> GDN ×45
              </span>
              <span className="flex items-center gap-1">
                <span className="w-2 h-2 rounded-xs bg-[#7EA8E8]" /> Full Attn ×15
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
