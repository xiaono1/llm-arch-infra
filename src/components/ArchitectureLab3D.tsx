import { Suspense, lazy, useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import {
  Box,
  Play,
  Pause,
  RotateCcw,
  Focus,
  Code2,
  GitFork,
  Sliders,
  Tag,
  Compass,
  ArrowRight,
  Layers,
} from 'lucide-react';
import type { ExpandLevel } from '../core/modelGraph';
import { QWEN35_ATLAS } from '../data/qwen35Graph';
import type { CameraPreset, LabelDisplayMode } from './three/ModelAtlas3D';

const ModelAtlas3D = lazy(() => import('./three/ModelAtlas3D'));

const LEVEL_TABS: { level: ExpandLevel; short: string; desc: string }[] = [
  { level: 1, short: 'L1 · 60层全景', desc: '15×(3:1) 重复主干' },
  { level: 2, short: 'L2 · 4层 3:1 宏块', desc: '3×GDN + 1×Attn + MoE' },
  { level: 3, short: 'L3 · 算子级透视', desc: 'GDN / Attn / MoE 内部' },
];

const DEFAULT_NODE_PER_LEVEL: Record<ExpandLevel, string> = {
  1: 'macro-b1',
  2: 'l4-attn',
  3: 'op-gdn-state',
};

export function ArchitectureLab3D() {
  const spec = QWEN35_ATLAS;

  const [level, setLevel] = useState<ExpandLevel>(2);
  const [selectedId, setSelectedId] = useState<string>('l4-attn');
  const [traceMode, setTraceMode] = useState(false);
  const [labelMode, setLabelMode] = useState<LabelDisplayMode>('smart');
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('iso');
  const [isPlaying, setIsPlaying] = useState(true);
  const [resetSignal, setResetSignal] = useState(0);
  const [rightTab, setRightTab] = useState<'inspector' | 'code' | 'tree'>('inspector');

  const visibleNodes = useMemo(
    () => spec.nodes.filter((n) => n.levels.includes(level)),
    [spec.nodes, level]
  );

  const selectedNode = useMemo(() => {
    const exact = spec.nodes.find((n) => n.id === selectedId);
    if (exact && exact.levels.includes(level)) return exact;
    return (
      spec.nodes.find((n) => n.id === DEFAULT_NODE_PER_LEVEL[level]) ??
      visibleNodes[0]
    );
  }, [spec.nodes, selectedId, level, visibleNodes]);

  // Direct incoming & outgoing connections in current level (Netron / Model-Atlas pattern)
  const { incoming, outgoing } = useMemo(() => {
    const edges = spec.edges.filter((e) => e.levels.includes(level));
    const inc = edges
      .filter((e) => e.target === selectedNode.id)
      .map((e) => ({
        edge: e,
        node: spec.nodes.find((n) => n.id === e.source),
      }))
      .filter((x) => x.node && x.node.levels.includes(level));

    const out = edges
      .filter((e) => e.source === selectedNode.id)
      .map((e) => ({
        edge: e,
        node: spec.nodes.find((n) => n.id === e.target),
      }))
      .filter((x) => x.node && x.node.levels.includes(level));

    return { incoming: inc, outgoing: out };
  }, [spec.edges, spec.nodes, level, selectedNode.id]);

  const handleChangeLevel = (next: ExpandLevel) => {
    setLevel(next);
    const keep = spec.nodes.find(
      (n) => n.id === selectedId && n.levels.includes(next)
    );
    if (!keep) {
      setSelectedId(DEFAULT_NODE_PER_LEVEL[next]);
    }
  };

  const handleJourneyClick = (nodeId: string, levelHint: ExpandLevel) => {
    setLevel(levelHint);
    setSelectedId(nodeId);
  };

  const handleCodeLineClick = (lineNumber: number) => {
    // Pick the first node matching this PyTorch forward() line
    const matchInLevel = visibleNodes.find((n) => n.codeLine === lineNumber);
    if (matchInLevel) {
      setSelectedId(matchInLevel.id);
      return;
    }
    const anyMatch = spec.nodes.find((n) => n.codeLine === lineNumber);
    if (anyMatch) {
      setLevel(anyMatch.levels[0]);
      setSelectedId(anyMatch.id);
    }
  };

  return (
    <section
      id="lab-3d"
      className="py-16 sm:py-24 border-b border-white/[0.06] relative"
    >
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        {/* Section Heading */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-5 mb-7">
          <div className="max-w-2xl">
            <div className="font-mono text-[11px] tracking-[0.16em] uppercase text-[#6CB894] mb-2.5 flex items-center gap-2">
              <Box className="w-3.5 h-3.5" />
              <span>3D Computation Graph Lab · Atlas Edition</span>
            </div>
            <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[#F4F1EA]">
              3D 计算图透视：<span className="text-[#6CB894]">{spec.name}</span>
            </h2>
            <p className="mt-2.5 text-[14px] leading-[1.8] text-[#9399A2]">
              借鉴 <span className="text-[#F4F1EA]">Model Atlas</span> 的可展开计算图范式：支持{' '}
              <span className="font-mono text-[12px] text-[#6CB894]">L1 60层全景</span> /{' '}
              <span className="font-mono text-[12px] text-[#6B9BD2]">L2 4层 3:1 宏块</span> /{' '}
              <span className="font-mono text-[12px] text-[#D97757]">L3 算子级透视</span>{' '}
              三层下钻，带真实箭头流向、Trace 追踪聚焦与 PyTorch <code className="font-mono text-[12px] text-[#F4F1EA]">forward()</code> 代码联动。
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
              <span className="text-[9px] px-1 rounded bg-white/[0.04]">Soon</span>
            </span>
            <span className="px-2.5 py-1.5 rounded-lg text-[11.5px] font-mono text-[#5E6570] cursor-not-allowed flex items-center gap-1.5">
              MiMo-V2-Flash
              <span className="text-[9px] px-1 rounded bg-white/[0.04]">Soon</span>
            </span>
          </div>
        </div>

        {/* Main Model-Atlas Workbench Card */}
        <div className="linear-card rounded-2xl overflow-hidden">
          {/* Top Toolbar: Hierarchy Levels + Trace + View Presets */}
          <div className="px-4 sm:px-5 py-3 border-b border-white/[0.07] bg-white/[0.018] flex flex-wrap items-center justify-between gap-2.5">
            {/* Left: 3-Level Expand/Collapse Switcher */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="hidden sm:inline-flex items-center gap-1 font-mono text-[10px] text-[#5E6570] uppercase mr-1">
                <Layers className="w-3 h-3" />
                Levels
              </span>
              <div className="inline-flex rounded-lg bg-[#08090A] p-0.5 border border-white/[0.09]">
                {LEVEL_TABS.map((t) => {
                  const active = level === t.level;
                  return (
                    <button
                      key={t.level}
                      type="button"
                      onClick={() => handleChangeLevel(t.level)}
                      className={`px-2.5 py-1 rounded-md font-mono text-[11px] transition-all cursor-pointer ${
                        active
                          ? 'bg-[#6CB894]/20 text-[#F4F1EA] border border-[#6CB894]/45'
                          : 'text-[#9399A2] hover:text-[#F4F1EA]'
                      }`}
                      title={t.desc}
                    >
                      {t.short}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Right: Trace, Labels, Camera Preset, Playback, Reset */}
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setTraceMode((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg font-mono text-[11px] border transition-all cursor-pointer ${
                  traceMode
                    ? 'bg-[#D97757]/20 border-[#D97757]/55 text-[#F4F1EA]'
                    : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                }`}
                title="仅高亮当前节点及其直接输入/输出连线"
              >
                <Focus className="w-3.5 h-3.5" />
                <span>Trace 聚焦</span>
              </button>

              <button
                type="button"
                onClick={() => setLabelMode((m) => (m === 'smart' ? 'all' : 'smart'))}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg font-mono text-[11px] border transition-all cursor-pointer ${
                  labelMode === 'all'
                    ? 'bg-[#6B9BD2]/20 border-[#6B9BD2]/50 text-[#F4F1EA]'
                    : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
                }`}
              >
                <Tag className="w-3 h-3" />
                <span>{labelMode === 'all' ? '全部形状' : '智能标签'}</span>
              </button>

              <button
                type="button"
                onClick={() =>
                  setCameraPreset((p) => (p === 'iso' ? 'front' : 'iso'))
                }
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] font-mono text-[11px] text-[#9399A2] hover:text-[#F4F1EA] transition-all cursor-pointer"
              >
                <Compass className="w-3.5 h-3.5 text-[#6B9BD2]" />
                <span>{cameraPreset === 'iso' ? '3D 透视' : '正视平面'}</span>
              </button>

              <button
                type="button"
                onClick={() => setIsPlaying((v) => !v)}
                className="p-1.5 rounded-lg bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA] transition-all cursor-pointer"
                title={isPlaying ? '暂停数据粒子' : '播放数据粒子'}
              >
                {isPlaying ? (
                  <Pause className="w-3.5 h-3.5 text-[#6CB894]" />
                ) : (
                  <Play className="w-3.5 h-3.5 text-[#D97757]" />
                )}
              </button>

              <button
                type="button"
                onClick={() => setResetSignal((n) => n + 1)}
                className="p-1.5 rounded-lg bg-white/[0.03] hover:bg-white/[0.08] border border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA] transition-all cursor-pointer"
                title="重置相机视角"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Center 3D Scene + Right Synced Inspector / Code / Tree */}
          <div className="grid grid-cols-1 lg:grid-cols-12">
            {/* Left 7/12: Model-Atlas 3D Computation Graph */}
            <div className="lg:col-span-7 border-b lg:border-b-0 lg:border-r border-white/[0.07]">
              <Suspense
                fallback={
                  <div className="h-[540px] sm:h-[600px] flex flex-col items-center justify-center gap-2 font-mono text-[12px] text-[#9399A2]">
                    <div className="w-6 h-6 rounded-full border-2 border-white/15 border-t-[#6CB894] animate-spin" />
                    <span>正在构建 Qwen3.5 3D 计算图...</span>
                  </div>
                }
              >
                <ModelAtlas3D
                  spec={spec}
                  level={level}
                  selectedId={selectedNode.id}
                  onSelectNode={setSelectedId}
                  onChangeLevel={handleChangeLevel}
                  traceMode={traceMode}
                  labelMode={labelMode}
                  cameraPreset={cameraPreset}
                  isPlaying={isPlaying}
                  resetSignal={resetSignal}
                />
              </Suspense>
            </div>

            {/* Right 5/12: Inspector | PyTorch Code | Module Tree */}
            <div className="lg:col-span-5 flex flex-col h-[540px] sm:h-[600px] bg-[#0B0D10]/70">
              {/* Right Panel Mode Tabs */}
              <div className="px-4 pt-3 pb-2.5 border-b border-white/[0.07] flex items-center justify-between gap-2 shrink-0">
                <div className="inline-flex rounded-lg bg-[#08090A] p-0.5 border border-white/[0.08]">
                  {(
                    [
                      { id: 'inspector', label: '算子详情', icon: Sliders },
                      { id: 'code', label: 'PyTorch 代码', icon: Code2 },
                      { id: 'tree', label: '结构树', icon: GitFork },
                    ] as const
                  ).map((tab) => {
                    const Icon = tab.icon;
                    const active = rightTab === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        onClick={() => setRightTab(tab.id)}
                        className={`px-2.5 py-1 rounded-md text-[11.5px] flex items-center gap-1.5 transition-all cursor-pointer ${
                          active
                            ? 'bg-white/[0.11] text-[#F4F1EA]'
                            : 'text-[#5E6570] hover:text-[#9399A2]'
                        }`}
                      >
                        <Icon className="w-3 h-3" />
                        <span>{tab.label}</span>
                      </button>
                    );
                  })}
                </div>
                <span className="font-mono text-[10px] text-[#5E6570]">
                  L{selectedNode.codeLine}
                </span>
              </div>

              {/* Scrollable Tab Body */}
              <div className="flex-1 overflow-y-auto p-4 sm:p-5">
                {rightTab === 'inspector' && (
                  <motion.div
                    key={selectedNode.id}
                    initial={{ opacity: 0, y: 5 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.18 }}
                    className="space-y-4"
                  >
                    {/* Header */}
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <span
                          className="font-mono text-[10px] uppercase tracking-widest px-1.5 py-0.5 rounded bg-white/[0.04] border border-white/[0.08]"
                          style={{ color: selectedNode.color }}
                        >
                          {selectedNode.kind.toUpperCase()} · LINE {selectedNode.codeLine}
                        </span>
                        {selectedNode.doubleClickLevel && (
                          <button
                            type="button"
                            onClick={() =>
                              handleChangeLevel(selectedNode.doubleClickLevel!)
                            }
                            className="font-mono text-[10.5px] text-[#6CB894] hover:underline cursor-pointer"
                          >
                            {selectedNode.doubleClickLevel > level
                              ? `展开至 L${selectedNode.doubleClickLevel} →`
                              : `折叠回 L${selectedNode.doubleClickLevel} ←`}
                          </button>
                        )}
                      </div>
                      <h3 className="mt-2 text-[17.5px] font-medium text-[#F4F1EA]">
                        {selectedNode.name}
                      </h3>
                      <div className="mt-1 font-mono text-[11px] text-[#9399A2]">
                        {selectedNode.formula}
                      </div>
                    </div>

                    {/* Input Shape -> Output Shape (Model-Atlas signature!) */}
                    <div className="rounded-xl bg-[#08090A] border border-white/[0.07] p-3.5 space-y-2.5">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-mono text-[#5E6570]">输入张量 Input</span>
                        <span className="font-mono text-[#9399A2] tabular-nums">
                          {selectedNode.inShape}
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[11px] pt-2 border-t border-white/[0.05]">
                        <span className="font-mono text-[#5E6570]">输出张量 Output</span>
                        <span
                          className="font-mono font-medium tabular-nums"
                          style={{ color: selectedNode.color }}
                        >
                          {selectedNode.outShape}
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[11px] pt-2 border-t border-white/[0.05]">
                        <span className="font-mono text-[#5E6570]">参数量 / 占比</span>
                        <span className="font-mono text-[#F4F1EA] tabular-nums">
                          {selectedNode.params}{' '}
                          <span className="text-[#5E6570]">({selectedNode.paramShare})</span>
                        </span>
                      </div>
                    </div>

                    {/* Direct Incoming / Outgoing Clickable Connections */}
                    <div className="grid grid-cols-2 gap-2.5">
                      <div className="rounded-lg bg-white/[0.02] border border-white/[0.06] p-2.5">
                        <div className="font-mono text-[9.5px] uppercase text-[#5E6570] mb-1.5">
                          上游输入 ({incoming.length})
                        </div>
                        {incoming.length === 0 ? (
                          <div className="font-mono text-[10.5px] text-[#5E6570]">入口节点</div>
                        ) : (
                          <div className="space-y-1">
                            {incoming.map(({ edge, node }) => (
                              <button
                                key={edge.id}
                                type="button"
                                onClick={() => setSelectedId(node!.id)}
                                className="w-full text-left font-mono text-[10.5px] text-[#9399A2] hover:text-[#F4F1EA] truncate cursor-pointer flex items-center gap-1"
                              >
                                <span
                                  className="w-1.5 h-1.5 rounded-full shrink-0"
                                  style={{ backgroundColor: node!.color }}
                                />
                                <span className="truncate">{node!.shortLabel ?? node!.name}</span>
                              </button>
                            ))}
                          </div>
                        )}
                      </div>

                      <div className="rounded-lg bg-white/[0.02] border border-white/[0.06] p-2.5">
                        <div className="font-mono text-[9.5px] uppercase text-[#5E6570] mb-1.5">
                          下游去向 ({outgoing.length})
                        </div>
                        {outgoing.length === 0 ? (
                          <div className="font-mono text-[10.5px] text-[#5E6570]">输出终点</div>
                        ) : (
                          <div className="space-y-1">
                            {outgoing.map(({ edge, node }) => (
                              <button
                                key={edge.id}
                                type="button"
                                onClick={() => setSelectedId(node!.id)}
                                className="w-full text-left font-mono text-[10.5px] text-[#9399A2] hover:text-[#F4F1EA] truncate cursor-pointer flex items-center gap-1"
                              >
                                <span
                                  className="w-1.5 h-1.5 rounded-full shrink-0"
                                  style={{ backgroundColor: node!.color }}
                                />
                                <span className="truncate">{node!.shortLabel ?? node!.name}</span>
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>

                    {/* AI Infra Co-Design Takeaway */}
                    <div className="editorial-callout rounded-r-lg px-3.5 py-3">
                      <div className="font-mono text-[10px] uppercase tracking-wider text-[#D97757] mb-1">
                        AI Infra 系统与硬件视角
                      </div>
                      <p className="text-[12.5px] leading-[1.72] text-[#F4F1EA]/90">
                        {selectedNode.infraNote}
                      </p>
                    </div>

                    {/* Quick Jump to Code */}
                    <button
                      type="button"
                      onClick={() => setRightTab('code')}
                      className="w-full py-2 rounded-lg bg-white/[0.03] hover:bg-white/[0.07] border border-white/[0.08] font-mono text-[11px] text-[#9399A2] hover:text-[#F4F1EA] transition-all cursor-pointer flex items-center justify-center gap-1.5"
                    >
                      <Code2 className="w-3.5 h-3.5 text-[#D97757]" />
                      <span>在 PyTorch forward() 第 {selectedNode.codeLine} 行中定位</span>
                    </button>
                  </motion.div>
                )}

                {rightTab === 'code' && (
                  <div>
                    <div className="font-mono text-[10.5px] text-[#9399A2] mb-2.5 flex items-center justify-between">
                      <span>modeling_qwen3_5_moe.py (精简前向逻辑)</span>
                      <span className="text-[#5E6570]">点击代码行联动 3D</span>
                    </div>
                    <div className="rounded-xl bg-[#07080A] border border-white/[0.07] py-2 font-mono text-[11px] leading-[1.75] overflow-x-auto">
                      {spec.codeLines.map((line, idx) => {
                        const lineNo = idx + 1;
                        const isHighlighted = selectedNode.codeLine === lineNo;
                        return (
                          <button
                            key={lineNo}
                            type="button"
                            onClick={() => handleCodeLineClick(lineNo)}
                            className={`w-full text-left px-3 py-0.5 flex items-baseline gap-3 transition-colors cursor-pointer whitespace-pre ${
                              isHighlighted
                                ? 'bg-[#D97757]/18 text-[#F4F1EA] border-l-2 border-[#D97757]'
                                : 'text-[#9399A2] hover:bg-white/[0.03] border-l-2 border-transparent'
                            }`}
                          >
                            <span
                              className={`w-5 text-right select-none shrink-0 text-[10px] ${
                                isHighlighted ? 'text-[#D97757]' : 'text-[#5E6570]'
                              }`}
                            >
                              {lineNo}
                            </span>
                            <span>{line}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {rightTab === 'tree' && (
                  <div className="space-y-2">
                    <div className="font-mono text-[10.5px] text-[#9399A2] mb-2">
                      当前层级 L{level} 节点列表（点击高亮 3D 节点）
                    </div>
                    {visibleNodes.map((n) => {
                      const isSel = n.id === selectedNode.id;
                      return (
                        <button
                          key={n.id}
                          type="button"
                          onClick={() => {
                            setSelectedId(n.id);
                            setRightTab('inspector');
                          }}
                          className={`w-full text-left px-3 py-2 rounded-lg border transition-all cursor-pointer flex items-center justify-between gap-2 ${
                            isSel
                              ? 'bg-white/[0.09] border-white/[0.22]'
                              : 'bg-white/[0.02] border-white/[0.06] hover:border-white/[0.14]'
                          }`}
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <span
                              className="w-2 h-2 rounded-full shrink-0"
                              style={{ backgroundColor: n.color }}
                            />
                            <span className="text-[12px] text-[#F4F1EA] truncate">
                              {n.name}
                            </span>
                          </div>
                          <span className="font-mono text-[10px] text-[#9399A2] shrink-0">
                            {n.outShape}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Clean Edge Semantics Strip (outside 3D viewport so it never overlaps bottom nodes) */}
          <div className="px-4 sm:px-5 py-2 border-t border-white/[0.06] bg-[#0A0C10] flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-[#9399A2]">
            <div className="flex flex-wrap items-center gap-3.5">
              <span className="flex items-center gap-1.5">
                <span className="w-3.5 h-0.5 bg-[#67C1DF]" />
                主数据流 (Top → Down)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-3.5 h-0.5 bg-[#D98BE8]" />
                残差跳连
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-3.5 border-t border-dashed border-[#DFB06E]" />
                权重复用 (Shared LM Head)
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-3.5 border-t border-dashed border-[#34D399]" />
                O(1) 状态递推
              </span>
            </div>
            <span className="text-[#5E6570]">
              单击选中 · 双击模块展开/折叠 · 拖拽旋转 / 滚轮缩放
            </span>
          </div>

          {/* Bottom Tensor Journey Bar (Model-Atlas signature!) */}
          <div className="px-4 sm:px-5 py-3 border-t border-white/[0.06] bg-[#08090B] flex flex-wrap items-center gap-x-1.5 gap-y-2">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#5E6570] shrink-0 mr-1">
              Tensor Journey:
            </span>
            {spec.journey.map((stop, i) => {
              const active = selectedNode.id === stop.nodeId;
              return (
                <div key={stop.nodeId} className="flex items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={() => handleJourneyClick(stop.nodeId, stop.levelHint)}
                    className={`px-2.5 py-1 rounded-md border font-mono text-[10.5px] transition-all cursor-pointer flex items-center gap-1.5 ${
                      active
                        ? 'bg-white/[0.11] border-white/[0.28] text-[#F4F1EA]'
                        : 'bg-white/[0.02] border-white/[0.07] text-[#9399A2] hover:text-[#F4F1EA] hover:border-white/[0.16]'
                    }`}
                  >
                    <span
                      className="w-1.5 h-1.5 rounded-full"
                      style={{ backgroundColor: stop.accent }}
                    />
                    <span className="text-[#F4F1EA]/90">{stop.label}</span>
                    <span style={{ color: stop.accent }}>{stop.shape}</span>
                  </button>
                  {i < spec.journey.length - 1 && (
                    <ArrowRight className="w-3 h-3 text-[#5E6570]" />
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
