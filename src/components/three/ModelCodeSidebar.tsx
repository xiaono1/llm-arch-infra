import { useEffect, useRef } from 'react';
import { Code2, ExternalLink, X } from 'lucide-react';

export interface CodeSidebarNode {
  id: string;
  title: string;
  codeRange: [number, number];
  upstreamLine: number;
  upstreamFile?: string;
}

interface ModelCodeSidebarProps {
  fileName: string;
  codeLines: string[];
  nodes: CodeSidebarNode[];
  selectedNode: CodeSidebarNode | null;
  getSourceUrl: (node: CodeSidebarNode | null) => string;
  sourceTitle: string;
  onSelectNode: (id: string) => void;
  onClose: () => void;
}

function renderPythonLine(line: string) {
  const commentIdx = line.indexOf('#');
  const codePart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
  const commentPart = commentIdx >= 0 ? line.slice(commentIdx) : '';

  const tokens = codePart.split(
    /(\b(?:class|def|return|for|in|if|else|import|from|super|self|and|or|not|is|None|True|False)\b)/g
  );

  return (
    <>
      {tokens.map((tok, i) => {
        if (/^(class|def|return|for|in|if|else|import|from|and|or|not|is)$/.test(tok)) {
          return (
            <span key={i} className="text-[#C792EA]">
              {tok}
            </span>
          );
        }
        if (tok === 'self' || tok === 'super') {
          return (
            <span key={i} className="text-[#E5957A]">
              {tok}
            </span>
          );
        }
        if (tok === 'None' || tok === 'True' || tok === 'False') {
          return (
            <span key={i} className="text-[#7DD3FC]">
              {tok}
            </span>
          );
        }
        return (
          <span key={i} className="text-[#D8DEE9]">
            {tok}
          </span>
        );
      })}
      {commentPart && <span className="text-[#64748B]">{commentPart}</span>}
    </>
  );
}

export function ModelCodeSidebar({
  fileName,
  codeLines,
  nodes,
  selectedNode,
  getSourceUrl,
  sourceTitle,
  onSelectNode,
  onClose,
}: ModelCodeSidebarProps) {
  const scrollBoxRef = useRef<HTMLDivElement>(null);
  const lineRefs = useRef<Record<number, HTMLDivElement | null>>({});

  const range = selectedNode?.codeRange ?? null;

  // Smoothly scroll ONLY the internal code sidebar container (never hijacks page scroll)
  useEffect(() => {
    if (!range || !scrollBoxRef.current) return;
    const targetEl = lineRefs.current[range[0]];
    if (!targetEl) return;
    const container = scrollBoxRef.current;
    const targetTop = targetEl.offsetTop - container.clientHeight * 0.28;
    container.scrollTo({
      top: Math.max(0, targetTop),
      behavior: 'smooth',
    });
  }, [range]);

  const handleLineClick = (lineNo: number) => {
    const match = nodes.find(
      (n) => lineNo >= n.codeRange[0] && lineNo <= n.codeRange[1]
    );
    if (match) onSelectNode(match.id);
  };

  const activeFile = selectedNode?.upstreamFile ?? fileName;

  return (
    <aside
      aria-label="PyTorch 模型定义代码"
      className="w-full lg:w-[44%] xl:w-[42%] h-[360px] lg:h-[640px] border-b lg:border-b-0 lg:border-r border-white/[0.07] bg-[#07090D] flex flex-col shrink-0"
    >
      {/* Sidebar Header */}
      <div className="px-3.5 py-2.5 border-b border-white/[0.06] bg-[#0B0E14] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <Code2 className="w-3.5 h-3.5 text-[#D97757] shrink-0" />
          <span className="font-mono text-[11px] text-[#F4F1EA] truncate">
            {activeFile}
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <a
            href={getSourceUrl(selectedNode)}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-white/[0.04] hover:bg-white/[0.09] border border-white/[0.08] font-mono text-[9.5px] text-[#9399A2] hover:text-[#F4F1EA] transition-colors"
            title={sourceTitle}
          >
            <span>HF 源码</span>
            <ExternalLink className="w-2.5 h-2.5" />
          </a>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded hover:bg-white/[0.07] text-[#5E6570] hover:text-[#F4F1EA] transition-colors cursor-pointer"
            title="收起代码侧边栏"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Active Definition Banner */}
      <div className="px-3.5 py-1.5 border-b border-white/[0.05] bg-[#090C11] flex items-center justify-between gap-2 font-mono text-[10px] shrink-0">
        {selectedNode ? (
          <>
            <span className="text-[#9399A2] truncate">
              已定位定义：
              <span className="text-[#F4F1EA] font-medium ml-1">
                {selectedNode.title}
              </span>
            </span>
            <span className="text-[#D97757] shrink-0">
              upstream L{selectedNode.upstreamLine}
            </span>
          </>
        ) : (
          <span className="text-[#5E6570]">
            点击右侧任意 3D 模块，自动定位并高亮对应 PyTorch 定义代码
          </span>
        )}
      </div>

      {/* Code Viewer */}
      <div
        ref={scrollBoxRef}
        className="flex-1 overflow-auto py-2.5 font-mono text-[11px] leading-[1.72] select-text"
      >
        {codeLines.map((line, idx) => {
          const lineNo = idx + 1;
          const isHighlighted =
            range !== null && lineNo >= range[0] && lineNo <= range[1];

          return (
            <div
              key={lineNo}
              ref={(el) => {
                lineRefs.current[lineNo] = el;
              }}
              onClick={() => handleLineClick(lineNo)}
              className={`px-3 py-[1px] flex items-baseline gap-3 whitespace-pre transition-colors cursor-pointer ${
                isHighlighted
                  ? 'bg-[#D97757]/16 border-l-2 border-[#D97757]'
                  : 'hover:bg-white/[0.03] border-l-2 border-transparent'
              }`}
            >
              <span
                className={`w-5 text-right select-none shrink-0 text-[10px] tabular-nums ${
                  isHighlighted ? 'text-[#D97757]' : 'text-[#495160]'
                }`}
              >
                {lineNo}
              </span>
              <span className="min-w-0">{renderPythonLine(line)}</span>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
