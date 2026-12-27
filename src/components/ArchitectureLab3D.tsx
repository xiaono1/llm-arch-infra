import { Suspense, lazy, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Box,
  Play,
  Pause,
  RotateCcw,
  Maximize2,
  Minimize2,
  ArrowDown,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { QWEN35_STAGES, type QwenStageId } from '../data/qwen35Modules';

const Qwen35Canvas = lazy(() => import('./three/Qwen35Canvas'));

export function ArchitectureLab3D() {
  const [activeStage, setActiveStage] = useState<QwenStageId>('gdn-block');
  const [exploded, setExploded] = useState(false);
  const [contextMode, setContextMode] = useState<'16K' | '1M'>('16K');
  const [isPlaying, setIsPlaying] = useState(true);
  const [resetSignal, setResetSignal] = useState(0);

  const stageIdx = Math.max(
    0,
    QWEN35_STAGES.findIndex((s) => s.id === activeStage)
  );
  const activeInfo = QWEN35_STAGES[stageIdx];

  const goPrev = () => {
    const nextIdx = (stageIdx - 1 + QWEN35_STAGES.length) % QWEN35_STAGES.length;
    setActiveStage(QWEN35_STAGES[nextIdx].id);
  };

  const goNext = () => {
    const nextIdx = (stageIdx + 1) % QWEN35_STAGES.length;
    setActiveStage(QWEN35_STAGES[nextIdx].id);
  };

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
              <span>Interactive 3D Architecture Blueprint · Pilot 01</span>
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[#F4F1EA]">
              3D 真实拓扑拆解：<span className="text-[#6CB894]">Qwen3.5-397B-A17B</span>
            </h2>
            <p className="mt-3 text-[14.5px] leading-[1.8] text-[#9399A2]">
              严格依据官方 <span className="font-mono text-[12.5px] text-[#F4F1EA]">config.json</span> 还原：
              左侧纵列真实呈现全部{' '}
              <span className="font-mono text-[12.5px] text-[#6CB894]">60 层 = 15×(3:1)</span>{' '}
              重复结构，右侧展开单组 4 层内部配对的{' '}
              <span className="text-[#F4F1EA]">(Mixer + 512 专家 MoE)</span>{' '}
              与自顶向下的张量形状流转。
            </p>
          </div>

          {/* Model Tabs */}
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
              <span className="text-[9px] px-1 rounded bg-white/[0.04] text-[#5E6570]">
                Soon
              </span>
            </span>
            <span className="px-2.5 py-1.5 rounded-lg text-[11.5px] font-mono text-[#5E6570] cursor-not-allowed flex items-center gap-1.5">
              MiMo-V2-Flash
              <span className="text-[9px] px-1 rounded bg-white/[0.04] text-[#5E6570]">
                Soon
              </span>
            </span>
          </div>
        </div>

        {/* Main 3D Workbench Card */}
        <div className="linear-card rounded-2xl overflow-hidden">
          {/* Controls Toolbar */}
          <div className="px-4 sm:px-6 py-3.5 border-b border-white/[0.07] bg-white/[0.015] flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              {/* Context Length 16K vs 1M Morph Switch */}
              <div className="inline-flex items-center rounded-lg bg-[#08090A] p-0.5 border border-white/[0.09]">
                <span className="px-2 font-mono text-[10px] text-[#5E6570] uppercase">
                  KV 长度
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
                <span>{exploded ? '收拢层距' : '拉开层距'}</span>
              </button>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setIsPlaying((v) => !v)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] font-mono text-[11px] text-[#9399A2] hover:text-[#F4F1EA] transition-all cursor-pointer"
              >
                {isPlaying ? (
                  <>
                    <Pause className="w-3 h-3 text-[#6CB894]" />
                    <span>暂停粒子流</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3 h-3 text-[#D97757]" />
                    <span>播放粒子流</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => setResetSignal((n) => n + 1)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] font-mono text-[11px] text-[#9399A2] hover:text-[#F4F1EA] transition-all cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                <span className="hidden sm:inline">重置视角</span>
              </button>
            </div>
          </div>

          {/* 3D Blueprint + Forward Pass Tensor Tracer Split */}
          <div className="grid grid-cols-1 lg:grid-cols-12">
            {/* Left 7/12: Three.js WebGL Stage with 3D-Projected Tensor Labels */}
            <div className="lg:col-span-7 border-b lg:border-b-0 lg:border-r border-white/[0.07] bg-[#08090B]">
              <Suspense
                fallback={
                  <div className="h-[520px] sm:h-[580px] flex flex-col items-center justify-center gap-2 font-mono text-[12px] text-[#9399A2]">
                    <div className="w-6 h-6 rounded-full border-2 border-white/15 border-t-[#6CB894] animate-spin" />
                    <span>正在加载 Qwen3.5 3D 架构拓扑...</span>
                  </div>
                }
              >
                <Qwen35Canvas
                  activeStage={activeStage}
                  onSelectStage={setActiveStage}
                  exploded={exploded}
                  contextMode={contextMode}
                  isPlaying={isPlaying}
                  resetSignal={resetSignal}
                />
              </Suspense>
            </div>

            {/* Right 5/12: Top-to-Bottom Forward Pass Tensor Tracer */}
            <div className="lg:col-span-5 p-5 sm:p-6 flex flex-col justify-between bg-[#0B0D10]/65">
              <div>
                {/* Stepper Header */}
                <div className="flex items-center justify-between gap-2 mb-3">
                  <span className="inline-flex items-center gap-1.5 font-mono text-[10.5px] uppercase tracking-wider text-[#9399A2]">
                    <ArrowDown className="w-3.5 h-3.5 text-[#D97757]" />
                    前向传播追踪 ({stageIdx + 1}/{QWEN35_STAGES.length})
                  </span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={goPrev}
                      className="p-1 rounded bg-white/[0.04] hover:bg-white/[0.1] border border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA] cursor-pointer"
                      aria-label="上一步"
                    >
                      <ChevronLeft className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={goNext}
                      className="p-1 rounded bg-white/[0.04] hover:bg-white/[0.1] border border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA] cursor-pointer"
                      aria-label="下一步"
                    >
                      <ChevronRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                {/* 7-Stage Pipeline Selector Pills */}
                <div className="flex flex-wrap gap-1.5 mb-5">
                  {QWEN35_STAGES.map((st) => {
                    const isSel = st.id === activeStage;
                    return (
                      <button
                        key={st.id}
                        type="button"
                        onClick={() => setActiveStage(st.id)}
                        className={`px-2 py-1 rounded-md font-mono text-[10px] border transition-all cursor-pointer flex items-center gap-1 ${
                          isSel
                            ? 'bg-white/[0.11] border-white/[0.26] text-[#F4F1EA]'
                            : 'bg-white/[0.02] border-white/[0.07] text-[#9399A2] hover:text-[#F4F1EA]'
                        }`}
                      >
                        <span style={{ color: st.accent }}>{st.stepNum}</span>
                        <span>
                          {st.id === 'embedding' && 'Embed'}
                          {st.id === 'macro-60l' && '60L(15×4)'}
                          {st.id === 'gdn-block' && 'L1-3 GDN'}
                          {st.id === 'gated-attn-block' && 'L4 Attn'}
                          {st.id === 'moe-ffn' && 'MoE'}
                          {st.id === 'lm-head' && 'LM Head'}
                          {st.id === 'mtp-branch' && 'MTP'}
                        </span>
                      </button>
                    );
                  })}
                </div>

                {/* Stage Detail + Tensor Shape Pipeline */}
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
                    <h3 className="mt-1 text-[17.5px] font-medium text-[#F4F1EA]">
                      {activeInfo.name}
                    </h3>
                  </div>

                  {/* Verified Config Specs */}
                  <div className="grid grid-cols-3 gap-2">
                    {activeInfo.configSpecs.map((spec) => (
                      <div
                        key={spec.label}
                        className="p-2.5 rounded-lg bg-[#08090A] border border-white/[0.06]"
                      >
                        <div className="font-mono text-[9.5px] text-[#5E6570]">
                          {spec.label}
                        </div>
                        <div className="mt-0.5 font-mono text-[11px] text-[#F4F1EA] leading-snug">
                          {spec.value}
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Step-by-Step Tensor Shape Flow Table */}
                  <div className="rounded-xl bg-[#08090A] border border-white/[0.07] p-3.5">
                    <div className="font-mono text-[9.5px] uppercase tracking-wider text-[#5E6570] mb-2.5">
                      张量形状演化 (Tensor Shape Flow ↓)
                    </div>
                    <div className="space-y-2">
                      {activeInfo.tensorPipeline.map((t, i) => (
                        <div
                          key={t.op}
                          className="flex items-start justify-between gap-2 text-[11.5px] pb-2 border-b border-white/[0.04] last:pb-0 last:border-b-0"
                        >
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="font-mono text-[9.5px] text-[#5E6570]">
                                {i + 1}.
                              </span>
                              <span className="font-medium text-[#F4F1EA]">
                                {t.op}
                              </span>
                            </div>
                            <div className="text-[11px] text-[#5E6570] mt-0.5 leading-snug">
                              {t.note}
                            </div>
                          </div>
                          <span
                            className="font-mono text-[10.5px] px-1.5 py-0.5 rounded bg-white/[0.04] shrink-0 tabular-nums"
                            style={{ color: activeInfo.accent }}
                          >
                            {t.shape}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Infra Insight */}
                  <div className="editorial-callout rounded-r-lg px-3.5 py-3">
                    <div className="font-mono text-[10px] uppercase tracking-wider text-[#D97757] mb-1">
                      AI Infra 软硬协同视角
                    </div>
                    <p className="text-[12.5px] leading-[1.7] text-[#F4F1EA]/90">
                      {activeInfo.infraInsight}
                    </p>
                  </div>
                </motion.div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
