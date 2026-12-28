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
import {
  QWEN35_CHAIN_NODES,
  QWEN35_PYTORCH_CODE,
  TRANSFORMERS_SOURCE_URL,
} from '../data/qwen35Chain';
import {
  KIMI_K3_CHAIN_NODES,
  KIMI_K3_LINEAR_SOURCE_URL,
  KIMI_K3_PYTORCH_CODE,
  KIMI_K3_VL_SOURCE_URL,
} from '../data/kimiK3Chain';
import { ModelCodeSidebar } from './three/ModelCodeSidebar';
import type { KvSimPreset } from './three/QwenChain3D';

const QwenChain3D = lazy(() => import('./three/QwenChain3D'));
const KimiK3Chain3D = lazy(() => import('./three/KimiK3Chain3D'));

type ActiveModel = 'qwen35' | 'kimik3';

const QWEN_KV_PRESETS: Record<Exclude<KvSimPreset, 'auto'>, { gqaGB: string }> = {
  '4K': { gqaGB: '0.12 GB' },
  '64K': { gqaGB: '1.92 GB' },
  '256K': { gqaGB: '7.68 GB' },
  '1M': { gqaGB: '30.72 GB' },
};

// Exact Kimi K3 BF16 single-sequence cache readout:
// 69L KDA = 69 × (96H × 128 × 128 × 2B) = 207 MiB ≈ 0.20 GB fixed
// 24L Gated MLA = 24 × (512 + 64) × 2B = 27 KiB/token -> @1M (1024K) = 28.31 GB
const KIMI_KV_PRESETS: Record<Exclude<KvSimPreset, 'auto'>, { mlaGB: string }> = {
  '4K': { mlaGB: '0.11 GB' },
  '64K': { mlaGB: '1.77 GB' },
  '256K': { mlaGB: '7.08 GB' },
  '1M': { mlaGB: '28.31 GB' },
};

export function ArchitectureLab3D() {
  const [activeModel, setActiveModel] = useState<ActiveModel>('qwen35');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [scaleByParams, setScaleByParams] = useState(false);
  const [showKvSim, setShowKvSim] = useState(true);
  const [kvPreset, setKvPreset] = useState<KvSimPreset>('auto');
  const [autoKvBlocks, setAutoKvBlocks] = useState(1);
  const [showCode, setShowCode] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);

  const isKimi = activeModel === 'kimik3';

  const handleSwitchModel = (model: ActiveModel) => {
    if (model === activeModel) return;
    setActiveModel(model);
    setSelectedId(null);
    setAutoKvBlocks(1);
  };

  const kvReadout =
    kvPreset === 'auto'
      ? {
          tokens: `${Math.round((autoKvBlocks / 16) * 1024)}K`,
          attnGB: isKimi
            ? `${((autoKvBlocks / 16) * 28.31).toFixed(2)} GB`
            : `${((autoKvBlocks / 16) * 30.72).toFixed(2)} GB`,
        }
      : {
          tokens: kvPreset,
          attnGB: isKimi
            ? KIMI_KV_PRESETS[kvPreset].mlaGB
            : QWEN_KV_PRESETS[kvPreset].gqaGB,
        };

  const activeNodes = isKimi ? KIMI_K3_CHAIN_NODES : QWEN35_CHAIN_NODES;
  const selectedNode = selectedId
    ? activeNodes.find((n) => n.id === selectedId) ?? null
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
              {isKimi
                ? 'Kimi K3 (2.8T-A104B) 3D 结构图'
                : 'Qwen3.5 (397B-A17B) 3D 结构图'}
            </h2>
          </div>

          {/* Model Tabs */}
          <div className="inline-flex flex-wrap items-center gap-1.5 p-1 rounded-xl bg-[#0D0F13] border border-white/[0.08] self-start">
            <button
              type="button"
              onClick={() => handleSwitchModel('qwen35')}
              className={`px-3 py-1.5 rounded-lg text-[12px] font-mono flex items-center gap-1.5 transition-all cursor-pointer ${
                !isKimi
                  ? 'bg-[#52C79A]/18 border border-[#52C79A]/45 text-[#F4F1EA]'
                  : 'border border-transparent text-[#9399A2] hover:text-[#F4F1EA] hover:bg-white/[0.04]'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  !isKimi ? 'bg-[#52C79A]' : 'bg-[#5E6570]'
                }`}
              />
              Qwen3.5 (397B-A17B)
            </button>

            <button
              type="button"
              onClick={() => handleSwitchModel('kimik3')}
              className={`px-3 py-1.5 rounded-lg text-[12px] font-mono flex items-center gap-1.5 transition-all cursor-pointer ${
                isKimi
                  ? 'bg-[#C084FC]/18 border border-[#C084FC]/45 text-[#F4F1EA]'
                  : 'border border-transparent text-[#9399A2] hover:text-[#F4F1EA] hover:bg-white/[0.04]'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  isKimi ? 'bg-[#C084FC]' : 'bg-[#5E6570]'
                }`}
              />
              Kimi K3 (2.8T-A104B)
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
                {isKimi
                  ? '↓ L0 Dense + 3:1 重复 × 23 组（共 93 层 · Block AttnRes）'
                  : '↓ 3:1 重复 × 15 次（共 60 层）'}
              </span>
              <span className="text-[#5E6570]">·</span>
              <span className="text-[#9399A2]">
                {isKimi
                  ? '2.8T 总参 / 104B 激活 · MXFP4 LatentMoE'
                  : '397B 总参 / 17B 激活 · GDN + GQA'}
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              {/* Toggleable Official PyTorch Code Sidebar */}
              <button
                type="button"
                onClick={() => setShowCode((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md font-mono text-[11px] border transition-all cursor-pointer ${
                  showCode
                    ? 'bg-[#D97757]/20 border-[#D97757]/55 text-[#F4F1EA]'
                    : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                }`}
                title="展开/收起 PyTorch 模型定义代码侧边栏"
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
                title="在右侧开启线性状态 O(1) vs 全注意力 O(N) KV Cache 3D 动态模拟"
              >
                <HardDrive className="w-3 h-3" />
                <span>KV 模拟</span>
              </button>

              {/* Optional V ∝ P & Param Labels Toggle */}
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

          {/* Optional Left Official Code Sidebar + Right 3D Viewport */}
          <div className="flex flex-col lg:flex-row">
            {showCode && (
              <ModelCodeSidebar
                fileName={isKimi ? 'modeling_kimi_linear.py' : 'modeling_qwen3_5_moe.py'}
                codeLines={isKimi ? KIMI_K3_PYTORCH_CODE : QWEN35_PYTORCH_CODE}
                nodes={activeNodes}
                selectedNode={selectedNode}
                getSourceUrl={(node) => {
                  if (!isKimi) {
                    return node
                      ? `${TRANSFORMERS_SOURCE_URL}#L${node.upstreamLine}`
                      : TRANSFORMERS_SOURCE_URL;
                  }
                  const base =
                    node?.upstreamFile === 'modeling_kimi_k3.py'
                      ? KIMI_K3_VL_SOURCE_URL
                      : KIMI_K3_LINEAR_SOURCE_URL;
                  return node ? `${base}#L${node.upstreamLine}` : base;
                }}
                sourceTitle={
                  isKimi
                    ? '在 moonshotai/Kimi-K3 仓库中打开官方源码'
                    : '在 huggingface/transformers 仓库中打开完整源码'
                }
                onSelectNode={setSelectedId}
                onClose={() => setShowCode(false)}
              />
            )}

            <div className="relative flex-1 min-w-0">
              {/* Prominent Floating Controls Hint Badge (Top-Left of 3D Viewport) */}
              <div className="pointer-events-none select-none absolute top-3 left-3 z-20 flex flex-wrap items-center gap-2 rounded-lg bg-[#0A0D13]/88 border border-white/[0.14] px-2.5 py-1.5 shadow-[0_6px_20px_rgba(0,0,0,0.55)] font-mono text-[10.5px] text-[#C8CDD5]">
                <span className="inline-flex items-center gap-1">
                  <kbd className="px-1.5 py-0.5 rounded bg-white/[0.09] border border-white/[0.16] text-[#F4F1EA] text-[9.5px]">
                    左键拖动
                  </kbd>
                  <span>旋转</span>
                </span>
                <span className="text-white/20">·</span>
                <span className="inline-flex items-center gap-1">
                  <kbd className="px-1.5 py-0.5 rounded bg-white/[0.09] border border-white/[0.16] text-[#F4F1EA] text-[9.5px]">
                    中/右键拖动
                  </kbd>
                  <span>平移</span>
                </span>
                <span className="text-white/20">·</span>
                <span className="inline-flex items-center gap-1">
                  <kbd className="px-1.5 py-0.5 rounded bg-white/[0.09] border border-white/[0.16] text-[#F4F1EA] text-[9.5px]">
                    滚轮
                  </kbd>
                  <span>缩放</span>
                </span>
                <span className="hidden sm:inline text-white/20">·</span>
                <span className="hidden sm:inline-flex items-center gap-1">
                  <kbd className="px-1.5 py-0.5 rounded bg-[#D97757]/20 border border-[#D97757]/40 text-[#F4F1EA] text-[9.5px]">
                    点击模块
                  </kbd>
                  <span>详情与源码</span>
                </span>
              </div>

              <Suspense
                fallback={
                  <div className="h-[580px] sm:h-[640px] flex items-center justify-center font-mono text-[12px] text-[#9399A2]">
                    正在加载 3D 结构图...
                  </div>
                }
              >
                {isKimi ? (
                  <KimiK3Chain3D
                    selectedId={selectedId}
                    onSelect={setSelectedId}
                    scaleByParams={scaleByParams}
                    showKvSim={showKvSim}
                    kvPreset={kvPreset}
                    onAutoKvStep={setAutoKvBlocks}
                    resetSignal={resetSignal}
                  />
                ) : (
                  <QwenChain3D
                    selectedId={selectedId}
                    onSelect={setSelectedId}
                    scaleByParams={scaleByParams}
                    showKvSim={showKvSim}
                    kvPreset={kvPreset}
                    onAutoKvStep={setAutoKvBlocks}
                    resetSignal={resetSignal}
                  />
                )}
              </Suspense>

              {/* Compact Bottom-Left KV Simulation Control Pill */}
              {showKvSim && (
                <div className="absolute bottom-3.5 left-3.5 max-w-[calc(100%-1.75rem)] z-20 rounded-xl bg-[#0A0D13]/92 border border-white/[0.12] px-3 py-2 shadow-[0_10px_28px_rgba(0,0,0,0.7)] flex flex-wrap items-center gap-x-2.5 gap-y-1.5 font-mono text-[10.5px]">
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
                    <span className="text-[#52C79A]">
                      {isKimi ? '69L KDA: 0.20 GB (恒定)' : '45L GDN: 0.09 GB (恒定)'}
                    </span>
                    <span className="text-[#5E6570]">·</span>
                    <span className="text-[#7EA8E8]">
                      {isKimi ? '24L MLA' : '15L GQA'} @{kvReadout.tokens}:{' '}
                      {kvReadout.attnGB}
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
                      <span className="text-[#F4F1EA] truncate">
                        {selectedNode.outShape}
                      </span>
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
                      <span>
                        在代码侧边栏查看定义 (L{selectedNode.codeRange[0]}–L
                        {selectedNode.codeRange[1]})
                      </span>
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Slim Bottom Tensor Journey Bar (Exact Grouped Repeat Structure) */}
          <div className="px-4 sm:px-5 py-2.5 border-t border-white/[0.06] bg-[#090B0F] flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10.5px]">
              <span className="text-[#5E6570] mr-1">张量旅程</span>
              {(() => {
                const chip = (id: string, label: string, color: string) => {
                  const active = selectedId === id;
                  return (
                    <button
                      type="button"
                      onClick={() => setSelectedId(active ? null : id)}
                      className={`px-1.5 py-0.5 rounded border transition-all cursor-pointer ${
                        active
                          ? 'bg-white/[0.14] border-white/35 text-[#F4F1EA]'
                          : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                      }`}
                    >
                      <span style={{ color: active ? '#F4F1EA' : color }}>{label}</span>
                    </button>
                  );
                };

                if (isKimi) {
                  return (
                    <>
                      {chip('moonvit', 'MoonViT-V2', '#60A5FA')}
                      <span className="text-[#64748B]">+</span>
                      {chip('embed', 'Embed · 7168', '#E07A9F')}
                      <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                      {chip('l0_mlp', 'L0 (KDA+Dense)', '#E5957A')}
                      <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                      <div className="inline-flex flex-wrap items-center gap-1 px-1.5 py-0.5 rounded-md bg-white/[0.02] border border-[#38B28E]/30">
                        {chip('l1_ar1', 'AttnRes', '#C084FC')}
                        <span className="text-[#5E6570]">·</span>
                        <span className="text-[#9399A2]">3×(</span>
                        {chip('l1_mix', 'KDA', '#38B28E')}
                        <span className="text-[#5E6570]">+</span>
                        {chip('l1_moe', 'LatentMoE', '#E38C5C')}
                        <span className="text-[#9399A2]">)</span>
                        <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                        <span className="text-[#9399A2]">1×(</span>
                        {chip('l4_mix', 'MLA', '#5B93E6')}
                        <span className="text-[#5E6570]">+</span>
                        {chip('l4_moe', 'LatentMoE', '#E38C5C')}
                        <span className="text-[#9399A2]">)</span>
                        <span className="text-[#38B28E] font-semibold ml-0.5">×23</span>
                      </div>
                      <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                      {chip('lm_head', 'LM Head · 163K', '#E8B866')}
                    </>
                  );
                }

                return (
                  <>
                    {chip('input', 'Input [B,S]', '#7DD3FC')}
                    <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                    {chip('embed', 'Embed · 4096', '#E879A9')}
                    <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                    <div className="inline-flex flex-wrap items-center gap-1 px-1.5 py-0.5 rounded-md bg-white/[0.02] border border-[#52C79A]/30">
                      <span className="text-[#9399A2]">3×(</span>
                      {chip('b0-mix', 'GDN', '#52C79A')}
                      <span className="text-[#5E6570]">+</span>
                      {chip('b0-moe', 'MoE', '#E38C5C')}
                      <span className="text-[#9399A2]">)</span>
                      <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                      <span className="text-[#9399A2]">1×(</span>
                      {chip('b3-mix', 'GQA', '#7EA8E8')}
                      <span className="text-[#5E6570]">+</span>
                      {chip('b3-moe', 'MoE', '#E38C5C')}
                      <span className="text-[#9399A2]">)</span>
                      <span className="text-[#52C79A] font-semibold ml-0.5">×15</span>
                    </div>
                    <ArrowRight className="w-2.5 h-2.5 text-[#5E6570]" />
                    {chip('lm-head', 'LM Head · 248K', '#E8B866')}
                    <span className="text-[#D97757]/80 font-semibold">+</span>
                    {chip('mtp', 'MTP (可选)', '#D97757')}
                  </>
                );
              })()}
            </div>

            <div className="hidden xl:flex items-center gap-3 font-mono text-[10px] text-[#5E6570]">
              {isKimi ? (
                <>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-xs bg-[#C084FC]" /> Block AttnRes
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-xs bg-[#38B28E]" /> 3× KDA
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-xs bg-[#5B93E6]" /> 1× MLA
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-xs bg-[#E38C5C]" /> 896E LatentMoE
                  </span>
                </>
              ) : (
                <>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-xs bg-[#52C79A]" /> 3× GDN
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-xs bg-[#7EA8E8]" /> 1× GQA
                  </span>
                  <span className="flex items-center gap-1">
                    <span className="w-2 h-2 rounded-xs bg-[#E38C5C]" /> 512E MoE
                  </span>
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
