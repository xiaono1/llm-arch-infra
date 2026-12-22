import { Github, BookOpen, ArrowUp } from 'lucide-react';
import { TECHNICAL_REFERENCES } from '../data/models';

export function Footer() {
  return (
    <footer className="py-16 sm:py-20 bg-[#060708]">
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        {/* Technical References */}
        <div className="pb-12 border-b border-white/[0.06]">
          <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.14em] text-[#9399A2] mb-5">
            <BookOpen className="w-3.5 h-3.5 text-[#D97757]" />
            <span>Selected Technical Reports &amp; Systems References</span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-3">
            {TECHNICAL_REFERENCES.map((ref, idx) => (
              <div
                key={ref.title}
                className="flex items-baseline gap-3 py-1.5 border-b border-white/[0.04]"
              >
                <span className="font-mono text-[10.5px] text-[#5E6570] shrink-0">
                  [{String(idx + 1).padStart(2, '0')}]
                </span>
                <div className="min-w-0">
                  <div className="text-[12.5px] text-[#F4F1EA]/88 leading-snug">
                    {ref.title}
                  </div>
                  <div className="mt-0.5 font-mono text-[10.5px] text-[#5E6570]">
                    {ref.org} · {ref.year} ·{' '}
                    <span className="text-[#9399A2]">{ref.topic}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Author Resume Card */}
        <div className="pt-10 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-6">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="font-serif text-lg text-[#F4F1EA]">
                Yangjie Xiao
              </span>
              <span className="font-mono text-[10.5px] px-2 py-0.5 rounded bg-[#D97757]/12 border border-[#D97757]/30 text-[#E5957A]">
                AI Infra &amp; Systems
              </span>
            </div>
            <p className="mt-1.5 text-[12.5px] text-[#9399A2] max-w-lg leading-relaxed">
              开源大模型架构演进与系统软硬协同可视化专题。使用 React · TypeScript · Tailwind CSS · 自研交互
              SVG 构建，部署于 GitHub Pages。
            </p>
          </div>

          <div className="flex items-center gap-2.5">
            <a
              href="https://github.com/xiaono1"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.1] text-[12px] text-[#F4F1EA] transition-all"
            >
              <Github className="w-3.5 h-3.5" />
              <span className="font-mono">github.com/xiaono1</span>
            </a>
            <a
              href="#top"
              aria-label="返回顶部"
              className="p-2 rounded-lg bg-white/[0.04] hover:bg-white/[0.09] border border-white/[0.08] text-[#9399A2] hover:text-[#F4F1EA] transition-all"
            >
              <ArrowUp className="w-4 h-4" />
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
}
