import { EpOverlapVisualizer } from './EpOverlapVisualizer';

const SPARSITY_BARS = [
  { name: 'Mixtral 8×7B', total: '46.7B', active: '12.9B', pct: 27.6, tag: 'Global 2023', color: '#6B9BD2' },
  { name: 'Hunyuan-Large', total: '389B', active: '52B', pct: 13.4, tag: 'CN 2024', color: '#6B9BD2' },
  { name: 'MiniMax-01', total: '456B', active: '45.9B', pct: 10.1, tag: 'CN 2025', color: '#6CB894' },
  { name: 'DeepSeek-V3', total: '671B', active: '37B', pct: 5.5, tag: 'CN 2024.12', color: '#D97757' },
  { name: 'GLM-5', total: '744B', active: '40B', pct: 5.4, tag: 'CN 2026', color: '#DFB06E' },
  { name: 'Xiaomi MiMo-V2-Flash', total: '309B', active: '15B', pct: 4.9, tag: 'CN 2025.12', color: '#DFB06E' },
  { name: 'Qwen3.5', total: '397B', active: '17B', pct: 4.3, tag: 'CN 2026', color: '#6CB894' },
  { name: 'Xiaomi MiMo-V2.5-Pro', total: '1.02T', active: '42B', pct: 4.1, tag: 'CN 2026', color: '#DFB06E' },
  { name: 'DeepSeek-V4 (Pro)', total: '1.6T', active: '49B', pct: 3.1, tag: 'CN 2026', color: '#D97757' },
];

const INFRA_PILLARS = [
  {
    code: '02.1',
    title: '拓扑感知路由 (Node-Limited Routing)',
    body: '细粒度 256–384 专家带来高跨机通信压力。DeepSeek-V3 显式约束每个 Token 最多路由到 ≤4 个物理节点，优先吃满机内 NVLink（900 GB/s）并收敛机间 IB/RoCE 流量，为后续通信掩盖留出余量。',
  },
  {
    code: '02.2',
    title: '无辅助损失均衡 (Aux-Loss-Free)',
    body: '传统 Aux-Loss 惩罚过重会损伤模型精度，过轻则产生热点专家，导致 EP 集群出现严重 Straggler（木桶效应）。通过动态微调路由 Bias 项实现近零损耗均衡，并在推理侧配冗余专家副本（EPLB）动态重排。',
  },
  {
    code: '02.3',
    title: 'PD 分离 + 超大规模 EP 推理',
    body: 'Prefill 是计算密集型而 Decode 是带宽密集型。将 Prefill 与 Decode 拆池后，Decode 侧可部署大规模 EP（如 EP32/EP64+），摊薄单卡权重体积、放大全局 Batch Size，并结合低延迟 RDMA 内核（DeepEP）打平尾延迟。',
  },
  {
    code: '02.4',
    title: 'RL 训推路由一致性 (Rollout Routing Replay)',
    body: '大规模强化学习（RL）中，推理引擎（vLLM/SGLang）与训练框架间的微小数值差异会导致 MoE Router 选出不同专家（Routing Drift）。小米 MiMo 等引入 R3 路由回放机制，在训练反向传播时对齐推理路由轨迹。',
  },
];

export function ChapterMoeEp() {
  return (
    <section
      id="moe-ep"
      className="py-20 sm:py-28 border-b border-white/[0.06] relative"
    >
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        <div className="max-w-3xl">
          <div className="font-mono text-[11px] tracking-[0.16em] uppercase text-[#DFB06E] mb-3">
            Chapter 02 · Sparse Scaling &amp; Expert Parallelism
          </div>
          <h2 className="font-serif text-3xl sm:text-4xl font-medium tracking-tight text-[#F4F1EA]">
            算力与容量解耦：高稀疏 MoE、专家并行与通信隐藏
          </h2>
          <p className="mt-4 text-[15px] leading-[1.85] text-[#9399A2]">
            从 Mixtral 8×7B 的粗粒度 8 专家破冰，到国产开源模型确立{' '}
            <span className="text-[#F4F1EA]">“共享专家 + 数百细粒度路由专家”</span>{' '}
            范式，总参跨入 300B–1.6T 万亿级而单 Token 激活比一路下探至{' '}
            <span className="font-mono text-[#DFB06E]">3.1%–5.5%</span>
            。但极高稀疏度把压力从纯 FLOPs 转移到了{' '}
            <span className="text-[#F4F1EA]">跨节点 All-to-All 通信与负载均衡</span>。
          </p>
        </div>

        {/* Sparsity Compression Chart + 4 System Pillars */}
        <div className="mt-10 grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left: Active Parameter Ratio Chart */}
          <div className="lg:col-span-5 linear-card rounded-2xl p-5 sm:p-6 flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between mb-1">
                <span className="font-mono text-[11px] uppercase tracking-wider text-[#9399A2]">
                  激活参数占比演进 (Active / Total)
                </span>
                <span className="font-mono text-[10px] text-[#DFB06E]">越低越稀疏</span>
              </div>
              <p className="text-[12px] text-[#5E6570] mb-5">
                三年内开源旗舰 MoE 激活比收敛近一个数量级，以通信换算力红利
              </p>

              <div className="space-y-3">
                {SPARSITY_BARS.map((item) => (
                  <div key={item.name}>
                    <div className="flex items-baseline justify-between text-[12px] mb-1">
                      <span className="text-[#F4F1EA] font-medium truncate pr-2">
                        {item.name}
                      </span>
                      <span className="font-mono text-[10.5px] text-[#9399A2] shrink-0 tabular-nums">
                        {item.active} / {item.total} ·{' '}
                        <span style={{ color: item.color }}>{item.pct}%</span>
                      </span>
                    </div>
                    <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{
                          width: `${Math.min(100, (item.pct / 30) * 100)}%`,
                          backgroundColor: item.color,
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="mt-6 pt-4 border-t border-white/[0.06] font-mono text-[10.5px] text-[#9399A2] leading-relaxed">
              注：低激活比大幅降低单 Token FLOPs，但全量权重仍需驻留集群显存，因此小 Batch 下反而极度依赖大 EP + 高效 All-to-All 通信。
            </div>
          </div>

          {/* Right: 4 Infra System Pillars */}
          <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            {INFRA_PILLARS.map((p) => (
              <div
                key={p.code}
                className="linear-card linear-card-hover rounded-2xl p-5 flex flex-col justify-between"
              >
                <div>
                  <div className="font-mono text-[11px] text-[#D97757] mb-2">
                    [ {p.code} ]
                  </div>
                  <h3 className="text-[15px] font-medium text-[#F4F1EA] leading-snug">
                    {p.title}
                  </h3>
                  <p className="mt-2.5 text-[13px] leading-[1.78] text-[#9399A2]">
                    {p.body}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Interactive EP Overlap Visualizer */}
        <div className="mt-8">
          <EpOverlapVisualizer />
        </div>
      </div>
    </section>
  );
}
