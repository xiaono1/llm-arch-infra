import { RooflineVisualizer } from './RooflineVisualizer';

const COMPUTE_CARDS = [
  {
    eyebrow: 'PRECISION CO-DESIGN',
    title: 'Tile / Block-wise FP8 原生训练',
    models: 'DeepSeek-V3 / V4 · 面向 Hopper / Blackwell',
    accent: '#6B9BD2',
    points: [
      '传统 Per-Tensor FP8 容易被激活异常值（Outliers）击穿动态范围；细粒度 1×128 Activation Tile + 128×128 Weight Block 缩放将误差锁死在局部。',
      '针对 Hopper WGMMA 硬件累加器内部位数受限的微架构陷阱，按固定周期将中间结果提升至 CUDA Core FP32 累加，兼顾 2× 算力与训练稳定性。',
      '不仅让 GEMM 吞吐翻倍，更将 MoE 的 All-to-All 激活通信量直接砍半。',
    ],
  },
  {
    eyebrow: 'SPECULATIVE CO-DESIGN',
    title: 'MTP 多 Token 预测与投机解码',
    models: 'DeepSeek-V3 · 小米 MiMo (3层 2.6×) · Qwen3.5 · Hy4',
    accent: '#6CB894',
    points: [
      '训练阶段增加轻量级 MTP 模块并行预测未来多步 Token，提升数据样本效率与模型内部长程规划表征。',
      '推理阶段直接零成本复用为 Speculative Decoding 草稿头：小米 MiMo-V2-Flash 通过 3 层 MTP 达到 ~3.6 Token 平均接受长度，端到端解码提速 2.6×。',
      '核心系统红利：一次权重 HBM 读取同时验证多个候选 Token，直接把 Decode 算术强度推向右上方。',
    ],
  },
  {
    eyebrow: '2026 FRONTIER SIGNALS',
    title: '残差拓扑与条件记忆：下一轮系统平衡',
    models: 'DeepSeek-V4 (mHC + Engram) · Hunyuan Hy4 (iHC) · GLM-5',
    accent: '#D97757',
    points: [
      'mHC / iHC（流形/恒等超连接）：用低秩多通道残差流替代单一残差加和，缓解超深高稀疏 MoE 的梯度退化与表示坍缩。',
      'Engram 条件记忆（O(1) 查表）：将高频静态知识从昂贵的 FFN 矩阵乘法卸载到可扩展条件内存检索，腾出宝贵的计算与片外带宽给动态推理。',
      '共同指向：未来 AI Infra 的优化边界正从“算子级”上移到“计算—显存—查表存储”的三元协同。',
    ],
  },
];

export function ChapterCompute() {
  return (
    <section
      id="compute-roofline"
      className="py-20 sm:py-28 border-b border-white/[0.06] relative"
    >
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        <div className="max-w-3xl">
          <div className="font-mono text-[11px] tracking-[0.16em] uppercase text-[#6CB894] mb-3">
            Chapter 03 · Precision, Arithmetic Intensity &amp; Roofline
          </div>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[#F4F1EA]">
            榨干硬件算术强度：FP8 原生训练、MTP 与 Roofline 跃迁
          </h2>
          <p className="mt-4 text-[15px] leading-[1.85] text-[#9399A2]">
            当 KV Cache 显存和跨机通信逐步被驯服，最后一个系统命题浮出水面：
            <span className="text-[#F4F1EA]">
              如何让单张 GPU 上近 2000 TFLOPS 的 Tensor Core 真正满转，而不是空等内存搬运？
            </span>{' '}
            原生细粒度 FP8 量化与 MTP 投机解码，正是这一阶段最具代表性的软硬协同双翼。
          </p>
        </div>

        {/* 3 Deep-Dive Cards */}
        <div className="mt-10 grid grid-cols-1 lg:grid-cols-3 gap-4">
          {COMPUTE_CARDS.map((card) => (
            <div
              key={card.title}
              className="linear-card linear-card-hover rounded-2xl p-5 sm:p-6 flex flex-col justify-between"
            >
              <div>
                <div
                  className="font-mono text-[10px] tracking-[0.14em] uppercase mb-2"
                  style={{ color: card.accent }}
                >
                  {card.eyebrow}
                </div>
                <h3 className="text-[17px] font-medium text-[#F4F1EA]">
                  {card.title}
                </h3>
                <div className="mt-1 font-mono text-[11px] text-[#5E6570]">
                  {card.models}
                </div>
                <ul className="mt-4 space-y-2.5 text-[13px] leading-[1.72] text-[#9399A2]">
                  {card.points.map((pt, idx) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span
                        className="mt-2 w-1.5 h-1.5 rounded-full shrink-0"
                        style={{ backgroundColor: card.accent }}
                      />
                      <span>{pt}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          ))}
        </div>

        {/* Interactive Roofline */}
        <div className="mt-8">
          <RooflineVisualizer />
        </div>
      </div>
    </section>
  );
}
