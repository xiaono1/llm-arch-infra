import { useState } from 'react';
import { motion } from 'framer-motion';
import { KvCacheSimulator } from './KvCacheSimulator';

interface AttentionPath {
  id: string;
  badge: string;
  title: string;
  models: string;
  color: string;
  complexity: string;
  kvScale: string;
  mechanism: string;
  infraImpact: string;
}

const ATTENTION_PATHS: AttentionPath[] = [
  {
    id: 'gqa',
    badge: 'PATH 01 · BASELINE',
    title: 'GQA 分组查询注意力',
    models: 'LLaMA 2/3 · Qwen2.5 · GLM-4',
    color: '#6B9BD2',
    complexity: 'O(N²)',
    kvScale: '1 / 8 MHA',
    mechanism:
      '多个 Query Head 共享同一组 Key/Value Head（常见 64Q:8KV），在不改变标准 FlashAttention 算子形态的前提下线性缩减 KV Cache。',
    infraImpact:
      '对 Tensor Parallelism（TP8 时每卡恰好 1 个 KV Head）和各类推理引擎最友好，但迈向 128K–1M 超长上下文时依然会撞上显存与带宽上限。',
  },
  {
    id: 'mla-dsa',
    badge: 'PATH 02 · LOW-RANK → SPARSE',
    title: 'MLA 低秩压缩 → DSA 稀疏索引',
    models: 'DeepSeek-V2/V3/V3.2/V4 · GLM-5 · Hunyuan Hy4',
    color: '#D97757',
    complexity: 'O(N²) → O(N·K)',
    kvScale: '~3.5% MHA',
    mechanism:
      'MLA 将 KV 投影到 512 维潜空间 c_KV，推理时将上投影矩阵吸收进 W_Q / W_O；V3.2/V4 与 GLM-5 进一步叠加 Lightning Indexer（DSA），仅对 Top-K 历史块做精确注意力。',
    infraImpact:
      '单卡大 Batch 并发上限暴涨；矩阵吸收把 Decode 从访存受限推向更高算术强度；DSA 则打破了长文本 Prefill 与扫描的二次算力墙。',
  },
  {
    id: 'hybrid-swa',
    badge: 'PATH 03 · SLIDING WINDOW MIX',
    title: 'Hybrid SWA 局部 + 全局混合',
    models: '小米 MiMo-V2-Flash (5:1) · V2.5-Pro (6:1) · Gemma 3',
    color: '#DFB06E',
    complexity: '局部 O(N·W) + 稀疏全局',
    kvScale: '1/6 – 1/7 GQA',
    mechanism:
      '大多数层仅关注极短滑动窗口（小米 MiMo 激进压到 128 tokens）并配可学习 Attention Sink Bias，每 6~7 层才保留 1 层全局注意力锚定长程依赖。',
    infraImpact:
      '无需复杂状态算子即可将 KV Cache 砍掉 6~7 倍，对现有 PagedAttention 与 Prefix Caching 基础设施兼容性极高，推理部署落地极快。',
  },
  {
    id: 'linear-hybrid',
    badge: 'PATH 04 · O(1) RECURRENT STATE',
    title: 'Linear / DeltaNet 混合架构',
    models: 'MiniMax-01/M1 (7:1) · Qwen3.5 (3:1) · Kimi Linear (3:1)',
    color: '#6CB894',
    complexity: 'O(N) 线性主干',
    kvScale: 'O(1) 固定状态为主',
    mechanism:
      '75%–87.5% 层采用 Lightning Attention / Gated DeltaNet / KDA 维护固定大小隐藏状态，仅保留 1/4–1/8 全注意力或 MLA 层负责精确检索（Needle-in-a-Haystack）。',
    infraImpact:
      '彻底切断 KV 显存随长度的线性膨胀，在 256K–1M 长思维链（Long CoT）和大规模 RL Rollout 场景下实现 4×–6× 解码吞吐跃升。',
  },
];

export function ChapterAttention() {
  const [selectedId, setSelectedId] = useState<string>('mla-dsa');
  const active =
    ATTENTION_PATHS.find((p) => p.id === selectedId) ?? ATTENTION_PATHS[1];

  return (
    <section
      id="attention"
      className="py-20 sm:py-28 border-b border-white/[0.06] relative"
    >
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        {/* Section header */}
        <div className="max-w-3xl">
          <div className="font-mono text-[11px] tracking-[0.16em] uppercase text-[#D97757] mb-3">
            Chapter 01 · The Memory &amp; Bandwidth Wall
          </div>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[#F4F1EA]">
            破局显存与带宽墙：Attention 的四条演化路径
          </h2>
          <p className="mt-4 text-[15px] leading-[1.85] text-[#9399A2]">
            在自回归解码（Decode）阶段，每生成 1 个新 Token，GPU 都必须把历史所有上下文的 KV Cache 从 HBM
            完整搬运到 SRAM 一次。当上下文从 4K 走向 1M、推理范式进入长思维链（Long CoT）与 Agent 多轮工具调用，
            <span className="text-[#F4F1EA]">
              HBM 容量上限与 3.35 TB/s 的带宽天花板
            </span>
            直接倒逼国产开源模型走出四条截然不同的架构突围路线。
          </p>
        </div>

        {/* Anthropic-style System Takeaway Callout */}
        <div className="mt-7 editorial-callout rounded-r-xl px-5 py-4 max-w-4xl">
          <div className="font-mono text-[10.5px] uppercase tracking-wider text-[#D97757] mb-1">
            First-Principles Infra Takeaway
          </div>
          <p className="text-[13.5px] leading-relaxed text-[#F4F1EA]/90">
            优化 Attention 的核心指标不止是理论 FLOPs，更是{' '}
            <span className="font-mono text-[#D97757]">Bytes / Token / Layer</span>
            。谁能把单个 Token 的常驻状态压得更小、访存更块化，谁就能在相同 GPU 集群上塞进更大的并发
            Batch Size，从而把推理系统从左侧的带宽受限区推向高吞吐区。
          </p>
        </div>

        {/* 4 Paths selector cards */}
        <div className="mt-10 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
          {ATTENTION_PATHS.map((path) => {
            const isSelected = path.id === selectedId;
            return (
              <button
                key={path.id}
                type="button"
                onClick={() => setSelectedId(path.id)}
                className={`text-left rounded-xl p-4 transition-all cursor-pointer border ${
                  isSelected
                    ? 'bg-[#14171D] border-white/[0.22] shadow-[0_0_0_1px_rgba(255,255,255,0.06)]'
                    : 'bg-[#0D0F13]/80 border-white/[0.07] hover:border-white/[0.15]'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-2.5">
                  <span
                    className="font-mono text-[9.5px] tracking-wider uppercase"
                    style={{ color: path.color }}
                  >
                    {path.badge}
                  </span>
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{
                      backgroundColor: path.color,
                      opacity: isSelected ? 1 : 0.35,
                    }}
                  />
                </div>
                <div className="text-[14px] font-medium text-[#F4F1EA]">
                  {path.title}
                </div>
                <div className="mt-1.5 font-mono text-[10.5px] text-[#5E6570] line-clamp-1">
                  {path.models}
                </div>
                <div className="mt-3 pt-2.5 border-t border-white/[0.06] flex items-center justify-between font-mono text-[10.5px]">
                  <span className="text-[#9399A2]">KV 规模</span>
                  <span style={{ color: path.color }}>{path.kvScale}</span>
                </div>
              </button>
            );
          })}
        </div>

        {/* Selected Path Detail Strip */}
        <motion.div
          key={active.id}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.25 }}
          className="mt-4 linear-card rounded-xl p-5 sm:p-6 grid grid-cols-1 md:grid-cols-12 gap-5 items-start"
        >
          <div className="md:col-span-4 border-b md:border-b-0 md:border-r border-white/[0.07] pb-4 md:pb-0 md:pr-5">
            <div className="font-mono text-[10.5px] uppercase tracking-wider" style={{ color: active.color }}>
              {active.models}
            </div>
            <h3 className="mt-1 text-[17px] font-medium text-[#F4F1EA]">{active.title}</h3>
            <div className="mt-3 flex flex-wrap gap-2">
              <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-white/[0.05] text-[#9399A2]">
                复杂度: <span className="text-[#F4F1EA]">{active.complexity}</span>
              </span>
              <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-white/[0.05] text-[#9399A2]">
                KV: <span style={{ color: active.color }}>{active.kvScale}</span>
              </span>
            </div>
          </div>
          <div className="md:col-span-4">
            <div className="font-mono text-[10px] uppercase tracking-wider text-[#5E6570] mb-1.5">
              核心结构机制
            </div>
            <p className="text-[13px] leading-[1.75] text-[#9399A2]">{active.mechanism}</p>
          </div>
          <div className="md:col-span-4">
            <div className="font-mono text-[10px] uppercase tracking-wider text-[#D97757] mb-1.5">
              AI Infra 系统意义
            </div>
            <p className="text-[13px] leading-[1.75] text-[#F4F1EA]/90">{active.infraImpact}</p>
          </div>
        </motion.div>

        {/* Interactive KV Cache Simulator */}
        <div className="mt-10">
          <KvCacheSimulator />
        </div>
      </div>
    </section>
  );
}
