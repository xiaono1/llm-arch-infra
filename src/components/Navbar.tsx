import { useEffect, useState } from 'react';
import { Github, Cpu } from 'lucide-react';

const NAV_ITEMS = [
  { id: 'lab-3d', num: '3D', label: 'Qwen3.5 透视' },
  { id: 'attention', num: '01', label: '显存与带宽墙' },
  { id: 'moe-ep', num: '02', label: 'MoE 与专家并行' },
  { id: 'compute-roofline', num: '03', label: 'FP8 · MTP · Roofline' },
  { id: 'timeline', num: '04', label: '开源演进图谱' },
];

export function Navbar() {
  const [activeId, setActiveId] = useState<string>('');
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => {
      setScrolled(window.scrollY > 24);
      const scrollPos = window.scrollY + 180;
      let current = '';
      for (const item of NAV_ITEMS) {
        const el = document.getElementById(item.id);
        if (el && el.offsetTop <= scrollPos) {
          current = item.id;
        }
      }
      setActiveId(current);
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  return (
    <header
      className={`fixed top-0 inset-x-0 z-50 transition-all duration-300 ${
        scrolled
          ? 'bg-[#08090A]/82 backdrop-blur-md border-b border-white/[0.07]'
          : 'bg-transparent border-b border-transparent'
      }`}
    >
      <div className="max-w-6xl mx-auto px-5 sm:px-8 h-14 flex items-center justify-between">
        <a
          href="#top"
          className="flex items-center gap-2.5 group focus:outline-none"
        >
          <span className="w-6 h-6 rounded-md bg-white/[0.05] border border-white/[0.1] flex items-center justify-center group-hover:border-[#D97757]/60 transition-colors">
            <Cpu className="w-3.5 h-3.5 text-[#D97757]" />
          </span>
          <span className="text-[13px] font-medium tracking-tight text-[#F4F1EA]">
            Architecture <span className="text-[#D97757] font-serif italic">×</span> Systems
          </span>
          <span className="hidden sm:inline-block font-mono text-[10px] px-1.5 py-0.5 rounded bg-white/[0.04] border border-white/[0.07] text-[#9399A2]">
            2023–2026
          </span>
        </a>

        <nav className="hidden md:flex items-center gap-1" aria-label="章节导航">
          {NAV_ITEMS.map((item) => {
            const isActive = activeId === item.id;
            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                className={`px-3 py-1.5 rounded-md text-[12px] transition-all flex items-center gap-1.5 ${
                  isActive
                    ? 'bg-white/[0.07] text-[#F4F1EA]'
                    : 'text-[#9399A2] hover:text-[#F4F1EA] hover:bg-white/[0.03]'
                }`}
              >
                <span
                  className={`font-mono text-[10px] ${
                    isActive ? 'text-[#D97757]' : 'text-[#5E6570]'
                  }`}
                >
                  {item.num}
                </span>
                <span>{item.label}</span>
              </a>
            );
          })}
        </nav>

        <a
          href="https://github.com/xiaono1"
          target="_blank"
          rel="noreferrer"
          className="flex items-center gap-2 px-2.5 py-1.5 rounded-md bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] hover:border-white/[0.16] text-[12px] text-[#9399A2] hover:text-[#F4F1EA] transition-all"
        >
          <Github className="w-3.5 h-3.5" />
          <span className="font-mono text-[11px]">@xiaono1</span>
        </a>
      </div>
    </header>
  );
}
