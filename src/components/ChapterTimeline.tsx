import { useMemo, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ChevronDown, Filter, RotateCcw } from 'lucide-react';
import {
  MODEL_FAMILIES,
  MODEL_MILESTONES,
  TECH_TAGS,
  type ModelFamily,
  type TechTag,
} from '../data/models';

const FAMILY_COLORS: Record<ModelFamily, string> = {
  DeepSeek: '#D97757',
  Qwen: '#6CB894',
  'Xiaomi MiMo': '#DFB06E',
  MiniMax: '#7AC7B8',
  Kimi: '#9B8CE0',
  GLM: '#E09F70',
  Hunyuan: '#6B9BD2',
  'Global Baseline': '#8A929E',
};

export function ChapterTimeline() {
  const [selectedFamily, setSelectedFamily] = useState<ModelFamily | 'ALL'>('ALL');
  const [selectedTag, setSelectedTag] = useState<TechTag | 'ALL'>('ALL');
  const [originFilter, setOriginFilter] = useState<'ALL' | 'CN' | 'Global'>('ALL');
  const [expandedId, setExpandedId] = useState<string | null>('mimo-v2-flash');

  const filtered = useMemo(() => {
    return MODEL_MILESTONES.filter((m) => {
      if (originFilter !== 'ALL' && m.origin !== originFilter) return false;
      if (selectedFamily !== 'ALL' && m.family !== selectedFamily) return false;
      if (selectedTag !== 'ALL' && !m.tags.includes(selectedTag)) return false;
      return true;
    });
  }, [selectedFamily, selectedTag, originFilter]);

  const hasFilter =
    selectedFamily !== 'ALL' || selectedTag !== 'ALL' || originFilter !== 'ALL';

  const resetFilters = () => {
    setSelectedFamily('ALL');
    setSelectedTag('ALL');
    setOriginFilter('ALL');
  };

  return (
    <section id="timeline" className="py-20 sm:py-28 border-b border-white/[0.06]">
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6">
          <div className="max-w-2xl">
            <div className="font-mono text-[11px] tracking-[0.16em] uppercase text-[#6B9BD2] mb-3">
              Chapter 04 · Open-Source Evolution Atlas (2023–2026)
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[#F4F1EA]">
              开源大模型演进全景图谱
            </h2>
            <p className="mt-3 text-[14.5px] leading-[1.8] text-[#9399A2]">
              以国产开源旗舰（DeepSeek、Qwen、小米 MiMo、MiniMax、Kimi、GLM、Hunyuan）为主线，嵌入国际关键基线（LLaMA、Mixtral、Gemma）作为坐标。点击任意节点展开完整
              AI Infra 系统解析。
            </p>
          </div>

          {/* Origin Switcher */}
          <div className="inline-flex self-start rounded-lg bg-[#0E1013] p-0.5 border border-white/[0.08]">
            {(
              [
                { id: 'ALL', label: `全部 (${MODEL_MILESTONES.length})` },
                {
                  id: 'CN',
                  label: `国产开源 (${MODEL_MILESTONES.filter((m) => m.origin === 'CN').length})`,
                },
                {
                  id: 'Global',
                  label: `国际基线 (${MODEL_MILESTONES.filter((m) => m.origin === 'Global').length})`,
                },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setOriginFilter(tab.id)}
                className={`px-3 py-1.5 rounded-md text-[12px] transition-all cursor-pointer ${
                  originFilter === tab.id
                    ? 'bg-white/[0.11] text-[#F4F1EA]'
                    : 'text-[#5E6570] hover:text-[#9399A2]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {/* Filter Bar */}
        <div className="mt-8 linear-card rounded-2xl p-4 sm:p-5 space-y-3.5">
          {/* Family filter */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1.5 font-mono text-[10.5px] text-[#5E6570] mr-1.5">
              <Filter className="w-3 h-3" />
              模型家族
            </span>
            <button
              type="button"
              onClick={() => setSelectedFamily('ALL')}
              className={`px-2.5 py-1 rounded-md font-mono text-[11px] transition-all cursor-pointer border ${
                selectedFamily === 'ALL'
                  ? 'bg-white/[0.1] border-white/[0.2] text-[#F4F1EA]'
                  : 'bg-transparent border-white/[0.06] text-[#9399A2] hover:text-[#F4F1EA]'
              }`}
            >
              全部
            </button>
            {MODEL_FAMILIES.map((fam) => {
              const active = selectedFamily === fam;
              return (
                <button
                  key={fam}
                  type="button"
                  onClick={() => setSelectedFamily(active ? 'ALL' : fam)}
                  className={`px-2.5 py-1 rounded-md font-mono text-[11px] transition-all cursor-pointer border flex items-center gap-1.5 ${
                    active
                      ? 'bg-white/[0.1] border-white/[0.22] text-[#F4F1EA]'
                      : 'bg-transparent border-white/[0.06] text-[#9399A2] hover:text-[#F4F1EA]'
                  }`}
                >
                  <span
                    className="w-1.5 h-1.5 rounded-full"
                    style={{ backgroundColor: FAMILY_COLORS[fam] }}
                  />
                  {fam}
                </button>
              );
            })}
          </div>

          {/* Tech tag filter */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t border-white/[0.06]">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-mono text-[10.5px] text-[#5E6570] mr-1.5">
                关键特性
              </span>
              {TECH_TAGS.map((tag) => {
                const active = selectedTag === tag;
                return (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => setSelectedTag(active ? 'ALL' : tag)}
                    className={`px-2.5 py-1 rounded-md font-mono text-[10.5px] transition-all cursor-pointer border ${
                      active
                        ? 'bg-[#D97757]/20 border-[#D97757]/55 text-[#F4F1EA]'
                        : 'bg-white/[0.02] border-white/[0.06] text-[#9399A2] hover:text-[#F4F1EA]'
                    }`}
                  >
                    #{tag}
                  </button>
                );
              })}
            </div>

            {hasFilter && (
              <button
                type="button"
                onClick={resetFilters}
                className="inline-flex items-center gap-1 font-mono text-[11px] text-[#D97757] hover:text-[#E5957A] cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                重置筛选 ({filtered.length})
              </button>
            )}
          </div>
        </div>

        {/* Timeline List */}
        <div className="mt-7 space-y-2.5">
          {filtered.length === 0 ? (
            <div className="linear-card rounded-xl p-10 text-center text-[13px] text-[#9399A2]">
              当前组合暂无匹配模型，点击上方“重置筛选”恢复完整图谱。
            </div>
          ) : (
            filtered.map((m) => {
              const isOpen = expandedId === m.id;
              const accent = FAMILY_COLORS[m.family];
              return (
                <div
                  key={m.id}
                  className={`rounded-xl border transition-all overflow-hidden ${
                    isOpen
                      ? 'bg-[#12151B] border-white/[0.18]'
                      : 'bg-[#0C0E12]/80 border-white/[0.07] hover:border-white/[0.14]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => setExpandedId(isOpen ? null : m.id)}
                    className="w-full text-left px-4 sm:px-5 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 cursor-pointer"
                  >
                    <div className="flex items-start sm:items-center gap-3.5 min-w-0">
                      <span className="font-mono text-[11px] text-[#5E6570] w-28 shrink-0 tabular-nums pt-0.5 sm:pt-0">
                        {m.date}
                      </span>
                      <span
                        className="w-2 h-2 rounded-full shrink-0 mt-1.5 sm:mt-0"
                        style={{ backgroundColor: accent }}
                      />
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[14.5px] font-medium text-[#F4F1EA]">
                            {m.name}
                          </span>
                          <span
                            className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-white/[0.04] border border-white/[0.07]"
                            style={{ color: accent }}
                          >
                            {m.family}
                          </span>
                          {m.origin === 'Global' && (
                            <span className="font-mono text-[9.5px] px-1.5 py-0.5 rounded bg-[#6B9BD2]/10 text-[#6B9BD2]">
                              国际基线
                            </span>
                          )}
                        </div>
                        <p className="mt-1 text-[12.5px] text-[#9399A2] line-clamp-1">
                          {m.headline}
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center justify-between sm:justify-end gap-4 pl-0 sm:pl-4 shrink-0">
                      <div className="text-left sm:text-right font-mono text-[11px] tabular-nums">
                        <div className="text-[#F4F1EA]">
                          {m.activeParams === m.totalParams ? (
                            m.totalParams
                          ) : (
                            <>
                              {m.activeParams}{' '}
                              <span className="text-[#5E6570]">/ {m.totalParams}</span>
                            </>
                          )}
                        </div>
                        <div className="text-[10px] text-[#5E6570]">
                          {m.activeRatio} · {m.contextLength}
                        </div>
                      </div>
                      <ChevronDown
                        className={`w-4 h-4 text-[#5E6570] transition-transform duration-200 ${
                          isOpen ? 'rotate-180 text-[#F4F1EA]' : ''
                        }`}
                      />
                    </div>
                  </button>

                  <AnimatePresence initial={false}>
                    {isOpen && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: 'auto', opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        transition={{ duration: 0.22 }}
                        className="overflow-hidden"
                      >
                        <div className="px-4 sm:px-5 pb-5 pt-2 border-t border-white/[0.06] grid grid-cols-1 md:grid-cols-12 gap-4 bg-[#090B0E]/60">
                          <div className="md:col-span-8">
                            <div className="font-mono text-[10px] uppercase tracking-wider text-[#D97757] mb-1.5">
                              AI Infra 系统与硬件协同解析
                            </div>
                            <p className="text-[13px] leading-[1.82] text-[#F4F1EA]/88">
                              {m.infraInsight}
                            </p>
                            <div className="mt-3 flex flex-wrap gap-1.5">
                              {m.tags.map((t) => (
                                <span
                                  key={t}
                                  className="font-mono text-[10px] px-2 py-0.5 rounded bg-white/[0.04] border border-white/[0.08] text-[#9399A2]"
                                >
                                  #{t}
                                </span>
                              ))}
                            </div>
                          </div>

                          <div className="md:col-span-4 md:border-l md:border-white/[0.06] md:pl-4 flex flex-col justify-between space-y-2.5">
                            <div>
                              <div className="font-mono text-[10px] uppercase tracking-wider text-[#5E6570]">
                                Attention 架构
                              </div>
                              <div className="mt-0.5 font-mono text-[12px] text-[#F4F1EA]">
                                {m.attentionType}
                              </div>
                            </div>
                            <div>
                              <div className="font-mono text-[10px] uppercase tracking-wider text-[#5E6570] mb-1.5">
                                关键工程锚点
                              </div>
                              <div className="flex flex-wrap gap-1.5">
                                {m.keyNumbers.map((kn) => (
                                  <span
                                    key={kn}
                                    className="font-mono text-[10.5px] px-2 py-0.5 rounded bg-[#D97757]/10 border border-[#D97757]/25 text-[#E5957A]"
                                  >
                                    {kn}
                                  </span>
                                ))}
                              </div>
                            </div>
                          </div>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              );
            })
          )}
        </div>
      </div>
    </section>
  );
}
