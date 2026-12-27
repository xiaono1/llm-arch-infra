import { Suspense, lazy, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Box,
  Layers,
  Play,
  Pause,
  RotateCcw,
  Maximize2,
  Minimize2,
} from 'lucide-react';
import { QWEN35_MODULES, type QwenModuleId } from '../data/qwen35Modules';

const Qwen35Canvas = lazy(() => import('./three/Qwen35Canvas'));

// Order matching the physical top-to-bottom 3D tower
const STACK_ORDER: QwenModuleId[] = [
  'mtp-head',
  'moe-grid',
  'gated-attn',
  'gdn-stack',
  'input-norm',
];

export function ArchitectureLab3D() {
  const [selectedModule, setSelectedModule] = useState<QwenModuleId>('gdn-stack');
  const [exploded, setExploded] = useState(false);
  const [contextMode, setContextMode] = useState<'16K' | '1M'>('16K');
  const [isPlaying, setIsPlaying] = useState(true);
  const [resetSignal, setResetSignal] = useState(0);

  const activeInfo =
    QWEN35_MODULES.find((m) => m.id === selectedModule) ?? QWEN35_MODULES[0];

  const orderedModules = STACK_ORDER.map(
    (id) => QWEN35_MODULES.find((m) => m.id === id)!
  );

  return (
    <section
      id="lab-3d"
      className="py-16 sm:py-24 border-b border-white/[0.06] relative"
    >
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        {/* Section Heading */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-5 mb-8">
          <div className="max-w-2xl">
            <div className="font-mono text-[11px] tracking-[0.16em] uppercase text-[#6CB894] mb-2.5 flex items-center gap-2">
              <Box className="w-3.5 h-3.5" />
              <span>Interactive 3D Architecture Lab · Pilot 01</span>
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[#F4F1EA]">
              3D 结构透视实验室：<span className="text-[#6CB894]">Qwen3.5</span> 混合架构
            </h2>
            <p className="mt-3 text-[14.5px] leading-[1.8] text-[#9399A2]">
              以单个 4 层重复宏模块还原 <span className="text-[#F4F1EA]">Qwen3.5-397B-A17B</span>{' '}
              的空间拓扑：自由拖拽旋转、点击各层拆解细节，并切换{' '}
              <span className="font-mono text-[12.5px] text-[#6B9BD2]">16K ↔ 1M</span>{' '}
              上下文亲眼对比 <span className="text-[#6CB894]">O(1) 递归状态</span> 与{' '}
              <span className="text-[#6B9BD2]">O(N) KV Cache</span> 的体积差异。
            </p>
          </div>

          {/* Model Tabs (extensible for DeepSeek-V3 & Xiaomi MiMo next) */}
          <div className="inline-flex flex-wrap items-center gap-1.5 p-1 rounded-xl bg-[#0D0F13] border border-white/[0.08] self-start">
            <button
              type="button"
              className="px-3 py-1.5 rounded-lg bg-[#6CB894]/18 border border-[#6CB894]/45 text-[12px] font-mono text-[#F4F1EA] flex items-center gap-1.5"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#6CB894]" />
              Qwen3.5 (397B-A17B)
            </button>
            <span className="px-2.5 py-1.5 rounded-lg text-[11.5px] font-mono text-[#5E6570] cursor-not-allowed flex items-center gap-1.5">
              DeepSeek-V3
              <span className="text-[9px] px-1 py-0.2 rounded bg-white/[0.04] text-[#5E6570]">
                Soon
              </span>
            </span>
            <span className="px-2.5 py-1.5 rounded-lg text-[11.5px] font-mono text-[#5E6570] cursor-not-allowed flex items-center gap-1.5">
              MiMo-V2-Flash
              <span className="text-[9px] px-1 py-0.2 rounded bg-white/[0.04] text-[#5E6570]">
                Soon
              </span>
            </span>
          </div>
        </div>

        {/* Main Linear 3D Workbench Card */}
        <div className="linear-card rounded-2xl overflow-hidden">
          {/* Interactive Controls Toolbar */}
          <div className="px-4 sm:px-6 py-3.5 border-b border-white/[0.07] bg-white/[0.015] flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              {/* Context Length 16K vs 1M Morph Switch */}
              <div className="inline-flex items-center rounded-lg bg-[#08090A] p-0.5 border border-white/[0.09]">
                <span className="px-2 font-mono text-[10px] text-[#5E6570] uppercase">
                  Context
                </span>
                {(['16K', '1M'] as const).map((ctx) => (
                  <button
                    key={ctx}
                    type="button"
                    onClick={() => setContextMode(ctx)}
                    className={`px-2.5 py-1 rounded-md font-mono text-[11px] transition-all cursor-pointer ${
                      contextMode === ctx
                        ? ctx === '1M'
                          ? 'bg-[#6B9BD2]/25 text-[#F4F1EA] border border-[#6B9BD2]/50'
                          : 'bg-white/[0.12] text-[#F4F1EA]'
                        : 'text-[#5E6570] hover:text-[#9399A2]'
                    }`}
                  >
                    {ctx}
                  </button>
                ))}
              </div>

              {/* Exploded View Toggle */}
              <button
                type="button"
                onClick={() => setExploded((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-mono text-[11px] border transition-all cursor-pointer ${
                  exploded
                    ? 'bg-[#D97757]/20 border-[#D97757]/50 text-[#F4F1EA]'
                    : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                }`}
              >
                {exploded ? (
                  <Minimize2 className="w-3.5 h-3.5 text-[#D97757]" />
                ) : (
                  <Maximize2 className="w-3.5 h-3.5" />
                )}
                <span>{exploded ? '收拢层级' : '爆炸拆解视图'}</span>
              </button>
            </div>

            {/* Playback & Reset */}
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setIsPlaying((v) => !v)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] font-mono text-[11px] text-[#9399A2] hover:text-[#F4F1EA] transition-all cursor-pointer"
              >
                {isPlaying ? (
                  <>
                    <Pause className="w-3 h-3 text-[#6CB894]" />
                    <span>暂停数据流</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3 h-3 text-[#D97757]" />
                    <span>播放数据流</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => setResetSignal((n) => n + 1)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] font-mono text-[11px] text-[#9399A2] hover:text-[#F4F1EA] transition-all cursor-pointer"
                title="重置 3D 相机视角"
              >
                <RotateCcw className="w-3 h-3" />
                <span className="hidden sm:inline">重置视角</span>
              </button>
            </div>
          </div>

          {/* 3D Canvas + Inspector Split */}
          <div className="grid grid-cols-1 lg:grid-cols-12">
            {/* Left 7/12: Three.js WebGL Stage */}
            <div className="lg:col-span-7 border-b lg:border-b-0 lg:border-r border-white/[0.07] bg-[#08090B]">
              <Suspense
                fallback={
                  <div className="h-[460px] sm:h-[520px] flex flex-col items-center justify-center gap-2 font-mono text-[12px] text-[#9399A2]">
                    <div className="w-6 h-6 rounded-full border-2 border-white/15 border-t-[#6CB894] animate-spin" />
                    <span>正在加载 Qwen3.5 WebGL 3D 模型...</span>
                  </div>
                }
              >
                <Qwen35Canvas
                  selectedModule={selectedModule}
                  onSelectModule={setSelectedModule}
                  exploded={exploded}
                  contextMode={contextMode}
                  isPlaying={isPlaying}
                  resetSignal={resetSignal}
                />
              </Suspense>
            </div>

            {/* Right 5/12: Layer Stack Selector + AI Infra Inspector */}
            <div className="lg:col-span-5 p-5 sm:p-6 flex flex-col justify-between bg-[#0B0D10]/60">
              <div>
                {/* Quick Layer Selector matching Top -> Bottom tower */}
                <div className="flex items-center justify-between mb-2.5">
                  <span className="inline-flex items-center gap-1.5 font-mono text-[10.5px] uppercase tracking-wider text-[#9399A2]">
                    <Layers className="w-3.5 h-3.5 text-[#D97757]" />
                    拓扑层级导航（自顶向下）
                  </span>
                </div>

                <div className="flex flex-wrap gap-1.5 mb-5">
                  {orderedModules.map((mod) => {
                    const active = mod.id === selectedModule;
                    return (
                      <button
                        key={mod.id}
                        type="button"
                        onClick={() => setSelectedModule(mod.id)}
                        className={`px-2.5 py-1 rounded-md font-mono text-[10.5px] border transition-all cursor-pointer flex items-center gap-1.5 ${
                          active
                            ? 'bg-white/[0.1] border-white/[0.24] text-[#F4F1EA]'
                            : 'bg-white/[0.02] border-white/[0.07] text-[#9399A2] hover:text-[#F4F1EA]'
                        }`}
                      >
                        <span
                          className="w-1.5 h-1.5 rounded-full"
                          style={{ backgroundColor: mod.accent }}
                        />
                        {mod.id === 'mtp-head' && 'MTP Head'}
                        {mod.id === 'moe-grid' && 'MoE (4.3%)'}
                        {mod.id === 'gated-attn' && '1× Full Attn'}
                        {mod.id === 'gdn-stack' && '3× DeltaNet'}
                        {mod.id === 'input-norm' && 'RMSNorm'}
                      </button>
                    );
                  })}
                </div>

                {/* Selected Module Inspector Card */}
                <motion.div
                  key={activeInfo.id}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.2 }}
                  className="space-y-4"
                >
                  <div>
                    <div
                      className="font-mono text-[10px] tracking-[0.14em] uppercase"
                      style={{ color: activeInfo.accent }}
                    >
                      {activeInfo.layerTag}
                    </div>
                    <h3 className="mt-1 text-[18px] font-medium text-[#F4F1EA]">
                      {activeInfo.name}
                    </h3>
                    <div className="mt-0.5 font-mono text-[11px] text-[#5E6570]">
                      {activeInfo.englishName}
                    </div>
                  </div>

                  {/* 3 Quantitative Spec Chips */}
                  <div className="grid grid-cols-3 gap-2">
                    {activeInfo.metrics.map((metric) => (
                      <div
                        key={metric.label}
                        className="p-2.5 rounded-lg bg-[#08090A] border border-white/[0.06]"
                      >
                        <div className="font-mono text-[9.5px] text-[#5E6570]">
                          {metric.label}
                        </div>
                        <div className="mt-1 font-mono text-[11px] text-[#F4F1EA] leading-snug">
                          {metric.value}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Mechanism */}
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-wider text-[#5E6570] mb-1">
                      结构机制
                    </div>
                    <p className="text-[13px] leading-[1.75] text-[#9399A2]">
                      {activeInfo.mechanism}
                    </p>
                  </div>

                  {/* Infra Insight Callout */}
                  <div className="editorial-callout rounded-r-lg px-3.5 py-3">
                    <div className="font-mono text-[10px] uppercase tracking-wider text-[#D97757] mb-1">
                      AI Infra 软硬协同视角
                    </div>
                    <p className="text-[12.5px] leading-[1.72] text-[#F4F1EA]/90">
                      {activeInfo.infraInsight}
                    </p>
                  </div>
                </motion.div>
              </div>

              {/* Legend Strip */}
              <div className="mt-5 pt-3.5 border-t border-white/[0.06] flex flex-wrap items-center gap-x-4 gap-y-1.5 font-mono text-[10px] text-[#5E6570]">
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-sm bg-[#6CB894]" />
                  GDN 线性层 / O(1) 状态
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-sm bg-[#6B9BD2]" />
                  门控全注意 / KV Slab
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-sm bg-[#D97757]" />
                  激活路由专家 / MTP
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-sm bg-[#DFB06E]" />
                  共享专家核心
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
