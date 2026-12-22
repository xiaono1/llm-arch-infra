import { useState } from 'react';
import { motion } from 'framer-motion';
import { GitCompareArrows, AlertTriangle } from 'lucide-react';

interface Block {
  id: string;
  label: string;
  sub: string;
  start: number; // 0..100 %
  width: number; // %
  color: string;
  border: string;
  textColor?: string;
}

export function EpOverlapVisualizer() {
  const [mode, setMode] = useState<'naive' | 'overlap'>('overlap');
  const [straggler, setStraggler] = useState(false);

  // Timeline blocks normalized onto a 0..100 scale
  // Naive mode takes ~100% total time with large GPU bubbles; Overlap finishes in ~64% (or ~76% with straggler)
  const naiveCompute: Block[] = [
    {
      id: 'n-attn-1',
      label: 'Attention',
      sub: 'Micro-A+B',
      start: 0,
      width: 22,
      color: 'rgba(107, 155, 210, 0.22)',
      border: 'rgba(107, 155, 210, 0.55)',
    },
    {
      id: 'n-bubble-1',
      label: 'GPU IDLE BUBBLE',
      sub: '等待 Dispatch',
      start: 22,
      width: 19,
      color: 'rgba(224, 93, 93, 0.1)',
      border: 'rgba(224, 93, 93, 0.45)',
      textColor: '#E07A7A',
    },
    {
      id: 'n-moe-1',
      label: straggler ? 'MoE GEMM (热点拖尾)' : 'MoE GEMM',
      sub: straggler ? 'Straggler +8%' : 'Routed Experts',
      start: 41,
      width: straggler ? 31 : 23,
      color: 'rgba(223, 176, 110, 0.24)',
      border: 'rgba(223, 176, 110, 0.6)',
    },
    {
      id: 'n-bubble-2',
      label: 'GPU IDLE BUBBLE',
      sub: '等待 Combine',
      start: straggler ? 72 : 64,
      width: 19,
      color: 'rgba(224, 93, 93, 0.1)',
      border: 'rgba(224, 93, 93, 0.45)',
      textColor: '#E07A7A',
    },
    {
      id: 'n-next',
      label: 'Next Attn',
      sub: 'Layer L+1',
      start: straggler ? 91 : 83,
      width: straggler ? 9 : 17,
      color: 'rgba(107, 155, 210, 0.18)',
      border: 'rgba(107, 155, 210, 0.4)',
    },
  ];

  const naiveComm: Block[] = [
    {
      id: 'nc-disp',
      label: 'All-to-All Dispatch',
      sub: 'NVLink / IB RDMA',
      start: 22,
      width: 19,
      color: 'rgba(217, 119, 87, 0.25)',
      border: 'rgba(217, 119, 87, 0.65)',
    },
    {
      id: 'nc-comb',
      label: 'All-to-All Combine',
      sub: 'Reduce + Return',
      start: straggler ? 72 : 64,
      width: 19,
      color: 'rgba(217, 119, 87, 0.25)',
      border: 'rgba(217, 119, 87, 0.65)',
    },
  ];

  // Two-batch Overlap (DualPipe / DeepEP style)
  const overlapCompute: Block[] = [
    {
      id: 'o-attn-a',
      label: 'Attn (A)',
      sub: 'Batch A',
      start: 0,
      width: 13,
      color: 'rgba(217, 119, 87, 0.24)',
      border: 'rgba(217, 119, 87, 0.6)',
    },
    {
      id: 'o-attn-b',
      label: 'Attn (B)',
      sub: '掩盖 Disp(A)',
      start: 13,
      width: 13,
      color: 'rgba(107, 155, 210, 0.24)',
      border: 'rgba(107, 155, 210, 0.6)',
    },
    {
      id: 'o-moe-a',
      label: straggler ? 'MoE (A) 拖尾' : 'MoE (A)',
      sub: '掩盖 Disp(B)',
      start: 26,
      width: straggler ? 20 : 14,
      color: 'rgba(217, 119, 87, 0.32)',
      border: 'rgba(217, 119, 87, 0.75)',
    },
    {
      id: 'o-moe-b',
      label: 'MoE (B)',
      sub: '掩盖 Comb(A)',
      start: straggler ? 46 : 40,
      width: 14,
      color: 'rgba(107, 155, 210, 0.32)',
      border: 'rgba(107, 155, 210, 0.75)',
    },
    {
      id: 'o-next-a',
      label: 'L+1 Attn (A)',
      sub: '掩盖 Comb(B)',
      start: straggler ? 60 : 54,
      width: 13,
      color: 'rgba(108, 184, 148, 0.24)',
      border: 'rgba(108, 184, 148, 0.6)',
    },
    {
      id: 'o-saved',
      label: straggler ? '节省 ~24% 延迟' : '节省 ~33% 端到端耗时',
      sub: straggler ? '热点拖尾引发约 12% 暴露' : '通信几乎完全隐藏',
      start: straggler ? 73 : 67,
      width: straggler ? 27 : 33,
      color: 'rgba(108, 184, 148, 0.06)',
      border: 'rgba(108, 184, 148, 0.3)',
      textColor: '#6CB894',
    },
  ];

  const overlapComm: Block[] = [
    {
      id: 'oc-disp-a',
      label: 'Dispatch (A)',
      sub: 'RDMA',
      start: 13,
      width: 13,
      color: 'rgba(217, 119, 87, 0.22)',
      border: 'rgba(217, 119, 87, 0.6)',
    },
    {
      id: 'oc-disp-b',
      label: 'Dispatch (B)',
      sub: 'RDMA',
      start: 26,
      width: 13,
      color: 'rgba(107, 155, 210, 0.22)',
      border: 'rgba(107, 155, 210, 0.6)',
    },
    {
      id: 'oc-comb-a',
      label: 'Combine (A)',
      sub: 'RDMA',
      start: straggler ? 46 : 40,
      width: 13,
      color: 'rgba(217, 119, 87, 0.22)',
      border: 'rgba(217, 119, 87, 0.6)',
    },
    {
      id: 'oc-comb-b',
      label: 'Combine (B)',
      sub: 'RDMA',
      start: straggler ? 60 : 54,
      width: 13,
      color: 'rgba(107, 155, 210, 0.22)',
      border: 'rgba(107, 155, 210, 0.6)',
    },
  ];

  const computeBlocks = mode === 'naive' ? naiveCompute : overlapCompute;
  const commBlocks = mode === 'naive' ? naiveComm : overlapComm;

  const smUtil =
    mode === 'naive' ? (straggler ? '62%' : '58%') : straggler ? '86%' : '95%';
  const commExposed =
    mode === 'naive' ? '100% 暴露' : straggler ? '约 12% 暴露' : '< 5% (近乎零暴露)';
  const stepTime =
    mode === 'naive' ? (straggler ? '1.08×' : '1.00×') : straggler ? '0.73×' : '0.67×';

  return (
    <div className="linear-card rounded-2xl overflow-hidden">
      {/* Header controls */}
      <div className="px-5 sm:px-6 py-4 border-b border-white/[0.07] bg-white/[0.015] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <GitCompareArrows className="w-4 h-4 text-[#DFB06E]" />
          <span className="text-[13px] font-medium text-[#F4F1EA]">
            交互时序图 · EP 专家并行 All-to-All 通信与计算重叠（Overlap）
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex rounded-lg bg-[#08090A] p-0.5 border border-white/[0.08]">
            <button
              type="button"
              onClick={() => setMode('naive')}
              className={`px-3 py-1 rounded-md text-[11.5px] transition-all cursor-pointer ${
                mode === 'naive'
                  ? 'bg-white/[0.12] text-[#F4F1EA]'
                  : 'text-[#5E6570] hover:text-[#9399A2]'
              }`}
            >
              朴素串行 EP
            </button>
            <button
              type="button"
              onClick={() => setMode('overlap')}
              className={`px-3 py-1 rounded-md text-[11.5px] transition-all cursor-pointer ${
                mode === 'overlap'
                  ? 'bg-[#D97757]/25 text-[#F4F1EA] border border-[#D97757]/40'
                  : 'text-[#5E6570] hover:text-[#9399A2]'
              }`}
            >
              双微批次 Overlap (DualPipe)
            </button>
          </div>

          <button
            type="button"
            onClick={() => setStraggler((s) => !s)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-mono text-[11px] border transition-all cursor-pointer ${
              straggler
                ? 'bg-[#E05D5D]/15 border-[#E05D5D]/50 text-[#F4A6A6]'
                : 'bg-white/[0.03] border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA]'
            }`}
          >
            <AlertTriangle className="w-3.5 h-3.5" />
            <span>{straggler ? '已注入热点专家拖尾' : '模拟热点专家 Straggler'}</span>
          </button>
        </div>
      </div>

      {/* Swimlanes */}
      <div className="p-5 sm:p-6 bg-grid-fine space-y-5">
        {/* Compute Stream Lane */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="font-mono text-[11px] text-[#F4F1EA] flex items-center gap-2">
              <span className="w-2 h-2 rounded-sm bg-[#6B9BD2]" />
              Compute Stream (GPU Tensor Core / SM)
            </span>
            <span className="font-mono text-[10px] text-[#5E6570]">Time →</span>
          </div>
          <div className="relative h-14 rounded-xl bg-[#08090A]/90 border border-white/[0.07] overflow-hidden">
            {computeBlocks.map((b) => (
              <motion.div
                key={`${mode}-${straggler}-${b.id}`}
                layout
                initial={{ opacity: 0, scaleX: 0.94 }}
                animate={{ opacity: 1, scaleX: 1 }}
                transition={{ duration: 0.3 }}
                style={{
                  left: `${b.start}%`,
                  width: `${b.width}%`,
                  backgroundColor: b.color,
                  borderColor: b.border,
                }}
                className="absolute top-1.5 bottom-1.5 rounded-lg border px-2 flex flex-col justify-center overflow-hidden"
              >
                <div
                  className="font-mono text-[10.5px] font-medium truncate"
                  style={{ color: b.textColor ?? '#F4F1EA' }}
                >
                  {b.label}
                </div>
                <div className="font-mono text-[9px] text-[#9399A2] truncate">
                  {b.sub}
                </div>
              </motion.div>
            ))}
          </div>
        </div>

        {/* Comm Stream Lane */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="font-mono text-[11px] text-[#F4F1EA] flex items-center gap-2">
              <span className="w-2 h-2 rounded-sm bg-[#D97757]" />
              Comm Stream (NVLink / IB RDMA All-to-All)
            </span>
            <span className="font-mono text-[10px] text-[#5E6570]">
              {mode === 'overlap' ? 'DeepEP 异步通信流与计算并发' : '串行阻塞，计算流等待通信完成'}
            </span>
          </div>
          <div className="relative h-14 rounded-xl bg-[#08090A]/90 border border-white/[0.07] overflow-hidden">
            {commBlocks.map((b) => (
              <motion.div
                key={`${mode}-${straggler}-${b.id}`}
                layout
                initial={{ opacity: 0, scaleX: 0.94 }}
                animate={{ opacity: 1, scaleX: 1 }}
                transition={{ duration: 0.3 }}
                style={{
                  left: `${b.start}%`,
                  width: `${b.width}%`,
                  backgroundColor: b.color,
                  borderColor: b.border,
                }}
                className="absolute top-1.5 bottom-1.5 rounded-lg border px-2 flex flex-col justify-center overflow-hidden"
              >
                <div className="font-mono text-[10.5px] font-medium text-[#F4F1EA] truncate">
                  {b.label}
                </div>
                <div className="font-mono text-[9px] text-[#9399A2] truncate">
                  {b.sub}
                </div>
              </motion.div>
            ))}
          </div>
        </div>

        {/* Metrics footer */}
        <div className="pt-2 grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="p-3.5 rounded-xl bg-[#0B0D10] border border-white/[0.06]">
            <div className="font-mono text-[10px] uppercase text-[#5E6570]">
              有效 SM 利用率
            </div>
            <div className="mt-1 font-mono text-lg font-medium text-[#F4F1EA] tabular-nums">
              {smUtil}
            </div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#0B0D10] border border-white/[0.06]">
            <div className="font-mono text-[10px] uppercase text-[#5E6570]">
              跨机 All-to-All 延迟暴露
            </div>
            <div className="mt-1 font-mono text-lg font-medium text-[#D97757] tabular-nums">
              {commExposed}
            </div>
          </div>
          <div className="p-3.5 rounded-xl bg-[#0B0D10] border border-white/[0.06]">
            <div className="font-mono text-[10px] uppercase text-[#5E6570]">
              单层相对耗时
            </div>
            <div className="mt-1 font-mono text-lg font-medium text-[#6CB894] tabular-nums">
              {stepTime}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
