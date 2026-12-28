import { motion } from 'framer-motion';
import { ArrowDownRight, Layers, Zap, HardDrive, Network } from 'lucide-react';

const HERO_METRICS = [
  {
    value: '93%+',
    label: 'KV Cache 极致压缩',
    sub: 'MLA · Hybrid SWA · Linear',
    accent: '#D97757',
    icon: HardDrive,
  },
  {
    value: '3.1% – 4.9%',
    label: '前沿 MoE 激活参数比',
    sub: 'DeepSeek-V4 · MiMo · Qwen3.5',
    accent: '#DFB06E',
    icon: Layers,
  },
  {
    value: '2.6× – 6×',
    label: '长上下文解码吞吐跃升',
    sub: '3-Layer MTP · 3:1 KDA/GDN',
    accent: '#6CB894',
    icon: Zap,
  },
  {
    value: '≤ 4 Nodes',
    label: '拓扑感知通信隐藏',
    sub: 'Node-Limited EP · DualPipe',
    accent: '#6B9BD2',
    icon: Network,
  },
];

function CoDesignBlueprintSvg() {
  return (
    <div className="relative linear-card rounded-2xl p-5 sm:p-6 overflow-hidden">
      <div className="flex items-center justify-between mb-4">
        <span className="font-mono text-[10px] tracking-widest uppercase text-[#9399A2]">
          Co-Design Feedback Loop
        </span>
        <span className="inline-flex items-center gap-1.5 font-mono text-[10px] text-[#D97757]">
          <span className="w-1.5 h-1.5 rounded-full bg-[#D97757] animate-pulse" />
          HARDWARE ↔ ARCH
        </span>
      </div>

      <svg
        viewBox="0 0 460 320"
        className="w-full h-auto select-none"
        role="img"
        aria-label="模型架构与硬件系统软硬协同闭环示意图"
      >
        <defs>
          <linearGradient id="warmLine" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#D97757" stopOpacity="0.2" />
            <stop offset="50%" stopColor="#D97757" stopOpacity="0.95" />
            <stop offset="100%" stopColor="#DFB06E" stopOpacity="0.3" />
          </linearGradient>
          <linearGradient id="coolLine" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#D97757" stopOpacity="0.8" />
            <stop offset="100%" stopColor="#6B9BD2" stopOpacity="0.8" />
          </linearGradient>
          <filter id="softGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feComposite in="SourceGraphic" in2="blur" operator="over" />
          </filter>
        </defs>

        {/* Subtle layer dividers */}
        <line x1="16" y1="104" x2="444" y2="104" stroke="rgba(255,255,255,0.06)" strokeDasharray="3 4" />
        <line x1="16" y1="212" x2="444" y2="212" stroke="rgba(255,255,255,0.06)" strokeDasharray="3 4" />

        {/* Layer labels */}
        <text x="16" y="20" fill="#8C94A0" fontSize="10" fontFamily="JetBrains Mono, monospace">
          01 / MODEL ARCHITECTURE
        </text>
        <text x="16" y="124" fill="#8C94A0" fontSize="10" fontFamily="JetBrains Mono, monospace">
          02 / SYSTEM &amp; PARALLELISM BRIDGE
        </text>
        <text x="16" y="232" fill="#8C94A0" fontSize="10" fontFamily="JetBrains Mono, monospace">
          03 / SILICON &amp; INTERCONNECT PHYSICS
        </text>

        {/* Vertical connecting paths */}
        {[82, 230, 378].map((x, idx) => (
          <g key={x}>
            <line
              x1={x}
              y1="82"
              x2={x}
              y2="138"
              stroke="url(#coolLine)"
              strokeWidth="1.2"
              strokeOpacity="0.55"
            />
            <line
              x1={x}
              y1="192"
              x2={x}
              y2="246"
              stroke="url(#coolLine)"
              strokeWidth="1.2"
              strokeOpacity="0.55"
            />
            {/* Animated pulse dot downward */}
            <circle r="2.6" fill={idx === 0 ? '#D97757' : idx === 1 ? '#DFB06E' : '#6CB894'} filter="url(#softGlow)">
              <animate
                attributeName="cx"
                values={`${x};${x}`}
                dur={`${2.6 + idx * 0.5}s`}
                repeatCount="indefinite"
              />
              <animate
                attributeName="cy"
                values="82;246"
                dur={`${2.6 + idx * 0.5}s`}
                repeatCount="indefinite"
              />
              <animate
                attributeName="opacity"
                values="0;1;1;0"
                dur={`${2.6 + idx * 0.5}s`}
                repeatCount="indefinite"
              />
            </circle>
          </g>
        ))}

        {/* Horizontal bridge line */}
        <path
          d="M 148 165 L 164 165 M 296 165 L 312 165"
          stroke="rgba(255,255,255,0.22)"
          strokeWidth="1.2"
        />

        {/* Row 1: Architecture nodes */}
        <g>
          <rect x="16" y="34" width="132" height="48" rx="8" fill="#13161B" stroke="rgba(217,119,87,0.45)" />
          <text x="82" y="54" textAnchor="middle" fill="#F4F1EA" fontSize="11" fontWeight="500">
            MLA · SWA · Linear
          </text>
          <text x="82" y="70" textAnchor="middle" fill="#D97757" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
            KV Low-Rank / O(1)
          </text>

          <rect x="164" y="34" width="132" height="48" rx="8" fill="#13161B" stroke="rgba(223,176,110,0.4)" />
          <text x="230" y="54" textAnchor="middle" fill="#F4F1EA" fontSize="11" fontWeight="500">
            Fine-Grained MoE
          </text>
          <text x="230" y="70" textAnchor="middle" fill="#DFB06E" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
            Shared + 3~5% Active
          </text>

          <rect x="312" y="34" width="132" height="48" rx="8" fill="#13161B" stroke="rgba(108,184,148,0.4)" />
          <text x="378" y="54" textAnchor="middle" fill="#F4F1EA" fontSize="11" fontWeight="500">
            FP8 · MTP · Engram
          </text>
          <text x="378" y="70" textAnchor="middle" fill="#6CB894" fontSize="9.5" fontFamily="JetBrains Mono, monospace">
            Tile Scale + Draft
          </text>
        </g>

        {/* Row 2: System Bridge nodes */}
        <g>
          <rect x="16" y="138" width="132" height="54" rx="8" fill="#0E1116" stroke="rgba(255,255,255,0.12)" />
          <text x="82" y="160" textAnchor="middle" fill="#F4F1EA" fontSize="10.5">
            Paged / Absorbed KV
          </text>
          <text x="82" y="177" textAnchor="middle" fill="#9399A2" fontSize="9" fontFamily="JetBrains Mono, monospace">
            IndexCache · DSA Tile
          </text>

          <rect x="164" y="138" width="132" height="54" rx="8" fill="#0E1116" stroke="rgba(255,255,255,0.12)" />
          <text x="230" y="160" textAnchor="middle" fill="#F4F1EA" fontSize="10.5">
            Large-EP · DualPipe
          </text>
          <text x="230" y="177" textAnchor="middle" fill="#9399A2" fontSize="9" fontFamily="JetBrains Mono, monospace">
            PD 分离 · R3 Replay
          </text>

          <rect x="312" y="138" width="132" height="54" rx="8" fill="#0E1116" stroke="rgba(255,255,255,0.12)" />
          <text x="378" y="160" textAnchor="middle" fill="#F4F1EA" fontSize="10.5">
            Speculative Verify
          </text>
          <text x="378" y="177" textAnchor="middle" fill="#9399A2" fontSize="9" fontFamily="JetBrains Mono, monospace">
            Roofline 右移提效
          </text>
        </g>

        {/* Row 3: Silicon Physics nodes */}
        <g>
          <rect x="16" y="246" width="132" height="54" rx="8" fill="rgba(107,155,210,0.08)" stroke="rgba(107,155,210,0.35)" />
          <text x="82" y="268" textAnchor="middle" fill="#6B9BD2" fontSize="10.5" fontWeight="500">
            HBM 容量与带宽墙
          </text>
          <text x="82" y="285" textAnchor="middle" fill="#9399A2" fontSize="9" fontFamily="JetBrains Mono, monospace">
            80–141GB · 3.35 TB/s
          </text>

          <rect x="164" y="246" width="132" height="54" rx="8" fill="rgba(107,155,210,0.08)" stroke="rgba(107,155,210,0.35)" />
          <text x="230" y="268" textAnchor="middle" fill="#6B9BD2" fontSize="10.5" fontWeight="500">
            NVLink / IB 通信墙
          </text>
          <text x="230" y="285" textAnchor="middle" fill="#9399A2" fontSize="9" fontFamily="JetBrains Mono, monospace">
            All-to-All · Straggler
          </text>

          <rect x="312" y="246" width="132" height="54" rx="8" fill="rgba(107,155,210,0.08)" stroke="rgba(107,155,210,0.35)" />
          <text x="378" y="268" textAnchor="middle" fill="#6B9BD2" fontSize="10.5" fontWeight="500">
            Tensor Core 算力墙
          </text>
          <text x="378" y="285" textAnchor="middle" fill="#9399A2" fontSize="9" fontFamily="JetBrains Mono, monospace">
            FP8 WGMMA · Op/Byte
          </text>
        </g>
      </svg>
    </div>
  );
}

export function Hero() {
  return (
    <section
      id="top"
      className="relative pt-28 pb-20 sm:pt-36 sm:pb-28 overflow-hidden border-b border-white/[0.06]"
    >
      {/* Blueprint grid + Anthropic warm radial glow (pure radial gradient without heavy CSS blur filter) */}
      <div className="absolute inset-0 bg-grid-blueprint pointer-events-none" />
      <div
        className="absolute -top-40 left-1/2 -translate-x-1/2 w-[960px] h-[540px] pointer-events-none opacity-80"
        style={{
          background:
            'radial-gradient(ellipse at 42% 38%, rgba(217, 119, 87, 0.14) 0%, rgba(107, 155, 210, 0.08) 42%, rgba(8, 9, 10, 0) 70%)',
        }}
      />

      <div className="relative max-w-6xl mx-auto px-5 sm:px-8">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-10 items-center">
          {/* Left editorial headline */}
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
            className="lg:col-span-7"
          >
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/[0.04] border border-white/[0.09] mb-6">
              <span className="w-1.5 h-1.5 rounded-full bg-[#D97757]" />
              <span className="font-mono text-[11px] tracking-wider text-[#9399A2]">
                SYSTEM-ARCHITECTURE CO-DESIGN · OPEN WEIGHTS 2023–2026
              </span>
            </div>

            <h1 className="font-serif text-4xl sm:text-5xl lg:text-[54px] font-medium tracking-[-0.02em] leading-[1.14] text-[#F4F1EA]">
              开源大模型架构演进
              <span className="block mt-1.5">
                <span className="italic text-[#D97757] font-normal mr-1.5">与</span>
                AI Infra 软硬协同图谱
              </span>
            </h1>

            <p className="mt-6 text-[15px] sm:text-[16px] leading-[1.8] text-[#9399A2] max-w-xl">
              从 <span className="text-[#F4F1EA]">LLaMA / Mixtral</span> 奠定工业基线，到{' '}
              <span className="text-[#F4F1EA]">
                DeepSeek、Qwen、小米 MiMo、MiniMax、Kimi、GLM、Hunyuan
              </span>{' '}
              主导全球开源架构革新——大模型的每一次结构跃迁，本质上都是对{' '}
              <span className="font-mono text-[13px] text-[#6B9BD2]">HBM 显存带宽</span>、
              <span className="font-mono text-[13px] text-[#DFB06E]">跨机 All-to-All 通信</span> 与{' '}
              <span className="font-mono text-[13px] text-[#D97757]">算术强度 Roofline</span>{' '}
              的底层回应。
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-3">
              <a
                href="#lab-3d"
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-[#F4F1EA] hover:bg-white text-[#08090A] text-[13px] font-medium transition-colors"
              >
                <span>进入 Qwen3.5 3D 透视</span>
                <ArrowDownRight className="w-4 h-4" />
              </a>
              <a
                href="#attention"
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.1] text-[#F4F1EA] text-[13px] transition-colors"
              >
                <span>KV Cache 显存模拟器</span>
              </a>
            </div>
          </motion.div>

          {/* Right bespoke animated blueprint */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.65, delay: 0.1, ease: [0.22, 1, 0.36, 1] }}
            className="lg:col-span-5"
          >
            <CoDesignBlueprintSvg />
          </motion.div>
        </div>

        {/* Bottom 4 quantitative anchors */}
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.2 }}
          className="mt-14 grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4"
        >
          {HERO_METRICS.map((m) => {
            const Icon = m.icon;
            return (
              <div
                key={m.label}
                className="linear-card linear-card-hover rounded-xl p-4 sm:p-5 flex flex-col justify-between"
              >
                <div className="flex items-center justify-between mb-3">
                  <span className="font-mono text-xl sm:text-2xl font-medium tracking-tight text-[#F4F1EA] tabular-nums">
                    {m.value}
                  </span>
                  <Icon className="w-4 h-4 opacity-80" style={{ color: m.accent }} />
                </div>
                <div>
                  <div className="text-[13px] font-medium text-[#F4F1EA]/90">{m.label}</div>
                  <div className="mt-1 font-mono text-[11px] text-[#5E6570]">{m.sub}</div>
                </div>
              </div>
            );
          })}
        </motion.div>
      </div>
    </section>
  );
}
