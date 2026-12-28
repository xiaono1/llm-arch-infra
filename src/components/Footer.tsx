import { BookOpen, ArrowUp } from 'lucide-react';
import { TECHNICAL_REFERENCES } from '../data/models';

export function Footer() {
  return (
    <footer className="py-14 sm:py-16 bg-[#060708]">
      <div className="max-w-6xl mx-auto px-5 sm:px-8">
        <div className="flex items-center justify-between gap-4 mb-5">
          <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.14em] text-[#9399A2]">
            <BookOpen className="w-3.5 h-3.5 text-[#D97757]" />
            <span>Selected Technical Reports &amp; Systems References</span>
          </div>
          <a
            href="#top"
            aria-label="返回顶部"
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.09] border border-white/[0.08] font-mono text-[11px] text-[#9399A2] hover:text-[#F4F1EA] transition-all"
          >
            <ArrowUp className="w-3.5 h-3.5" />
            <span>Top</span>
          </a>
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
    </footer>
  );
}
