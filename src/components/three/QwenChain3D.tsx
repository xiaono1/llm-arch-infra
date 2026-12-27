import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export interface ChainNodeInfo {
  id: string;
  title: string;
  label?: string; // Rendered as zero-lag Hi-DPI WebGL Sprite glued to the 3D block
  subLabel?: string;
  kind: 'io' | 'embed' | 'norm' | 'gdn' | 'attn' | 'moe' | 'add' | 'repeat' | 'lm' | 'mtp';
  paramsB: number; // Parameters in Billions (used directly for V ∝ P cube-root sizing!)
  paramsText: string;
  pos: [number, number, number];
  size: [number, number, number]; // [w(X), h(Y), d(Z)]
  color: string;
  groupId?: string;
  inShape: string;
  outShape: string;
  summary: string;
}

export interface ChainEdgeInfo {
  from: string;
  to: string;
  kind: 'data' | 'residual' | 'reuse';
  arcOutX?: number;
}

export interface ChainGroupInfo {
  id: string;
  title: string;
  badge: string;
  color: string;
  minY: number;
  maxY: number;
}

// =============================================================================
// TRUE 3D VOLUME PROPORTIONALITY: V = w * h * d ∝ Params (edge ∝ P^(1/3))
// Reference 1.0B block = [2.2, 0.56, 1.32]
//   GDN (0.07B)      -> cbrt(0.07)=0.412 -> [0.91, 0.23, 0.54]  (1× volume)
//   Full Attn (0.11B)-> cbrt(0.11)=0.479 -> [1.05, 0.27, 0.63]  (1.57× volume)
//   MTP (0.55B)      -> cbrt(0.55)=0.819 -> [1.80, 0.46, 1.08]  (7.9× volume)
//   Emb / LM (1.02B) -> cbrt(1.02)=1.007 -> [2.22, 0.56, 1.33]  (14.6× volume)
//   MoE FFN (6.45B)  -> cbrt(6.45)=1.861 -> [4.09, 1.04, 2.46]  (92× volume!)
// =============================================================================
function sizeFromParamsB(paramsB: number): [number, number, number] {
  const s = Math.cbrt(Math.max(paramsB, 0.001));
  return [
    Number((2.2 * s).toFixed(2)),
    Number((0.56 * s).toFixed(2)),
    Number((1.32 * s).toFixed(2)),
  ];
}

// Programmatically build the pure TOP-TO-BOTTOM vertical chain with zero overlap
function buildQwen35VerticalChain(): {
  nodes: ChainNodeInfo[];
  edges: ChainEdgeInfo[];
  groups: ChainGroupInfo[];
} {
  const nodes: ChainNodeInfo[] = [];
  const edges: ChainEdgeInfo[] = [];
  const groups: ChainGroupInfo[] = [];

  let cursorY = 10.5; // Starts at TOP (+Y) and flows strictly DOWNWARD (-Y)

  const pushNode = (
    spec: Omit<ChainNodeInfo, 'pos'>,
    gapBefore = 0.42
  ): ChainNodeInfo => {
    const h = spec.size[1];
    if (nodes.length > 0) {
      cursorY -= gapBefore + h / 2;
    } else {
      cursorY -= h / 2;
    }
    const node: ChainNodeInfo = {
      ...spec,
      pos: [0, Number(cursorY.toFixed(2)), 0],
    };
    cursorY -= h / 2;
    nodes.push(node);
    return node;
  };

  // 1. TOP: Input & Embedding
  const inputNode = pushNode({
    id: 'input',
    title: '输入 Token IDs',
    label: '输入',
    subLabel: '[B, S]',
    kind: 'io',
    paramsB: 0,
    paramsText: '0',
    size: [1.5, 0.24, 0.85],
    color: '#7DD3FC',
    inShape: '[B, S]',
    outShape: '[B, S]',
    summary: '离散输入序列（248,320 大词表提升中文与代码压缩率，直接缩短有效长度 S）。',
  }, 0);

  const embNode = pushNode({
    id: 'embed',
    title: 'Token Embedding',
    label: 'emb',
    subLabel: '1.02B',
    kind: 'embed',
    paramsB: 1.02,
    paramsText: '1.02B',
    size: sizeFromParamsB(1.02),
    color: '#E879A9',
    inShape: '[B, S]',
    outShape: '[B, S, 4096]',
    summary: '词嵌入矩阵 [248320 × 4096]（1.02B 参数，3D 体积按 P^(1/3) 真实缩放）。',
  }, 0.34);
  edges.push({ from: inputNode.id, to: embNode.id, kind: 'data' });

  let prevId = embNode.id;

  // 2. 4 REAL VERTICAL LAYERS: L1 GDN -> L2 GDN -> L3 GDN -> L4 Full Attn (3:1 Macro-Block!)
  const blockDefs = [
    { prefix: 'b0', layer: 'L1', isAttn: false, title: 'Block 0 · GDN', badge: 'L1 · 6.52B' },
    { prefix: 'b1', layer: 'L2', isAttn: false, title: 'Block 1 · GDN', badge: 'L2 · 6.52B' },
    { prefix: 'b2', layer: 'L3', isAttn: false, title: 'Block 2 · GDN', badge: 'L3 · 6.52B' },
    { prefix: 'b3', layer: 'L4', isAttn: true, title: 'Block 3 · Full Attn', badge: 'L4 · 6.56B' },
  ];

  blockDefs.forEach((b) => {
    const groupTopY = cursorY - 0.34;
    const mixParamsB = b.isAttn ? 0.11 : 0.07;
    const mixColor = b.isAttn ? '#7EA8E8' : '#52C79A';

    const n1 = pushNode({
      id: `${b.prefix}-n1`,
      title: `${b.layer} · Zero-Centered RMSNorm`,
      kind: 'norm',
      paramsB: 0.000004,
      paramsText: '4K',
      size: [0.85, 0.06, 0.5],
      color: '#5EEAD4',
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: '零中心归一化，抑制深层混合架构与 RL 阶段权重漂移（仅 4K 参数，呈极薄切片）。',
    }, 0.46);
    edges.push({ from: prevId, to: n1.id, kind: 'data' });

    const mix = pushNode({
      id: `${b.prefix}-mix`,
      title: b.isAttn
        ? `${b.layer} · Gated Full Attention (16:1 GQA)`
        : `${b.layer} · Gated DeltaNet (线性注意力)`,
      label: b.isAttn ? 'attn' : 'gdn',
      subLabel: b.isAttn ? '0.11B' : '0.07B',
      kind: b.isAttn ? 'attn' : 'gdn',
      paramsB: mixParamsB,
      paramsText: b.isAttn ? '0.11B' : '0.07B',
      size: sizeFromParamsB(mixParamsB),
      color: mixColor,
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: b.isAttn
        ? '[B, S, 4096] · KV[B,2,S,256]'
        : '[B, S, 4096] · Sₜ[B,64,128²]',
      summary: b.isAttn
        ? '每 4 层 1 层（全网 15 层）：32Q:2KV 极致 16:1 GQA + Sigmoid 输出门控。注意其 0.11B 体积约为 GDN 的 1.57 倍，但远小于下方 MoE！'
        : '每 4 层占 3 层（全网 45 层）：O(1) 恒定递归状态 [B, 64, 128, 128]。仅 0.07B 参数，体积仅为配对 MoE 的 1/92！',
    }, 0.22);
    edges.push({ from: n1.id, to: mix.id, kind: 'data' });

    const a1 = pushNode({
      id: `${b.prefix}-a1`,
      title: `${b.layer} · Mixer 残差相加 (+)`,
      kind: 'add',
      paramsB: 0,
      paramsText: '0',
      size: [0.22, 0.22, 0.22],
      color: '#CBD5E1',
      groupId: b.prefix,
      inShape: '2 × [B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: 'x ← x + Mixer(RMSNorm(x)) 残差汇合点。',
    }, 0.2);
    edges.push({ from: mix.id, to: a1.id, kind: 'data' });
    edges.push({ from: n1.id, to: a1.id, kind: 'residual', arcOutX: 1.55 });

    const n2 = pushNode({
      id: `${b.prefix}-n2`,
      title: `${b.layer} · Pre-MoE RMSNorm`,
      kind: 'norm',
      paramsB: 0.000004,
      paramsText: '4K',
      size: [0.85, 0.06, 0.5],
      color: '#5EEAD4',
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: '稀疏 MoE 前馈入口归一化（4K 参数）。',
    }, 0.2);
    edges.push({ from: a1.id, to: n2.id, kind: 'data' });

    // MASSIVE 6.45B MoE Monolith (92x volume of GDN!)
    const moe = pushNode({
      id: `${b.prefix}-moe`,
      title: `${b.layer} · 512 专家细粒度 MoE FFN`,
      label: 'moe',
      subLabel: '6.45B',
      kind: 'moe',
      paramsB: 6.45,
      paramsText: '6.45B (0.14B active)',
      size: sizeFromParamsB(6.45),
      color: '#E38C5C',
      groupId: b.prefix,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096] (Top-10+1)',
      summary:
        '每层 512 路由专家（Top-10 激活）+ 1 共享专家，单层 6.45B 参数！按 V∝P 缩放后呈巨大方体，直观展示 MoE 占据全网 97%+ 权重。',
    }, 0.24);
    edges.push({ from: n2.id, to: moe.id, kind: 'data' });

    const a2 = pushNode({
      id: `${b.prefix}-a2`,
      title: `${b.layer} · MoE 残差相加 (+)`,
      kind: 'add',
      paramsB: 0,
      paramsText: '0',
      size: [0.22, 0.22, 0.22],
      color: '#CBD5E1',
      groupId: b.prefix,
      inShape: '2 × [B, S, 4096]',
      outShape: '[B, S, 4096]',
      summary: 'x ← x + MoE(RMSNorm(x))，输出向下流入下一层。',
    }, 0.22);
    edges.push({ from: moe.id, to: a2.id, kind: 'data' });
    edges.push({ from: n2.id, to: a2.id, kind: 'residual', arcOutX: 2.85 });

    groups.push({
      id: b.prefix,
      title: b.title,
      badge: b.badge,
      color: mixColor,
      maxY: groupTopY,
      minY: cursorY - 0.14,
    });

    prevId = a2.id;
  });

  // 3. FOLDED ×14 REPEATING MACRO-BLOCKS (56 Layers, 368.2B = 92.7% of model)
  const repeatNode = pushNode({
    id: 'repeat-14',
    title: '×14 相同 3:1 宏块 (L5–L60 · 共 56 层)',
    label: '×14 宏块',
    subLabel: '368.2B',
    kind: 'repeat',
    paramsB: 368.2,
    paramsText: '368.2B (92.7%)',
    // Distinct folded multi-plate stack wider & taller than single MoE
    size: [4.65, 1.55, 2.7],
    color: '#818CF8',
    inShape: '[B, S, 4096]',
    outShape: '[B, S, 4096]',
    summary:
      '上方展开的 4 层 3:1 宏块（Block 0–3）在深层主干中重复 15 遍，此处折叠展示其余 14 组（56 层，占整网 92.7% 参数）。',
  }, 0.52);
  edges.push({ from: prevId, to: repeatNode.id, kind: 'data' });

  // 4. BOTTOM: Final RMSNorm -> LM Head -> Output (+ MTP Side Branch)
  const finalNorm = pushNode({
    id: 'final-norm',
    title: 'Final Zero-Centered RMSNorm',
    kind: 'norm',
    paramsB: 0.000004,
    paramsText: '4K',
    size: [1.1, 0.06, 0.65],
    color: '#5EEAD4',
    inShape: '[B, S, 4096]',
    outShape: 'hₜ: [B, S, 4096]',
    summary: '第 60 层末端归一化，输出 hₜ 同时送给下方 LM Head 与右侧 MTP 投机分支。',
  }, 0.42);
  edges.push({ from: repeatNode.id, to: finalNorm.id, kind: 'data' });

  const lmHead = pushNode({
    id: 'lm-head',
    title: 'LM Head (Vocab Classifier)',
    label: 'LM Head',
    subLabel: '1.02B',
    kind: 'lm',
    paramsB: 1.02,
    paramsText: '1.02B',
    size: sizeFromParamsB(1.02),
    color: '#E8B866',
    inShape: '[B, S, 4096]',
    outShape: '[B, S, 248320]',
    summary: '线性分类头 [4096 × 248320]（1.02B 参数，与顶部的 Embedding 等体积），同时被右侧 MTP 分支复用权重。',
  }, 0.34);
  edges.push({ from: finalNorm.id, to: lmHead.id, kind: 'data' });

  const outNode = pushNode({
    id: 'output',
    title: '输出 Logits (xₜ₊₁)',
    label: '输出',
    subLabel: '[B, S, 248320]',
    kind: 'io',
    paramsB: 0,
    paramsText: '0',
    size: [1.5, 0.24, 0.85],
    color: '#7DD3FC',
    inShape: '[B, S, 248320]',
    outShape: '[B, S, 248320]',
    summary: '采样生成主干下一 Token xₜ₊₁。',
  }, 0.34);
  edges.push({ from: lmHead.id, to: outNode.id, kind: 'data' });

  // MTP Branch cleanly to the right of LM Head, fed by Final Norm and looping dashed reuse arc back into LM Head
  const mtpSize = sizeFromParamsB(0.55);
  const mtpNode: ChainNodeInfo = {
    id: 'mtp',
    title: 'MTP 投机解码分支 (复用 LM Head)',
    label: 'mtp',
    subLabel: '~0.55B',
    kind: 'mtp',
    paramsB: 0.55,
    paramsText: '~0.55B',
    pos: [3.35, lmHead.pos[1], 0],
    size: mtpSize,
    color: '#D97757',
    inShape: 'Concat[hₜ, Emb(xₜ₊₁)] [B,1,8192]',
    outShape: '[B, 1, 4096] → Shared LM Head',
    summary: '拼接 hₜ 与 xₜ₊₁ 嵌入（8192→4096）经单层轻量块后，沿金色虚线复用 LM Head 并行预测 xₜ₊₂。',
  };
  nodes.push(mtpNode);
  edges.push({ from: finalNorm.id, to: mtpNode.id, kind: 'data' });
  edges.push({ from: mtpNode.id, to: lmHead.id, kind: 'reuse' });

  return { nodes, edges, groups };
}

const BUILT = buildQwen35VerticalChain();
export const QWEN35_CHAIN_NODES = BUILT.nodes;
export const QWEN35_CHAIN_EDGES = BUILT.edges;
export const QWEN35_CHAIN_GROUPS = BUILT.groups;

export const TENSOR_JOURNEY = [
  { nodeId: 'input', label: 'B×S', color: '#7DD3FC' },
  { nodeId: 'embed', label: 'emb · 1.02B', color: '#E879A9' },
  { nodeId: 'b0-mix', label: 'gdn · 0.07B', color: '#52C79A' },
  { nodeId: 'b0-moe', label: 'moe · 6.45B', color: '#E38C5C' },
  { nodeId: 'b3-mix', label: 'attn · 0.11B', color: '#7EA8E8' },
  { nodeId: 'repeat-14', label: '×14 · 368B', color: '#818CF8' },
  { nodeId: 'lm-head', label: 'LM · 1.02B', color: '#E8B866' },
  { nodeId: 'mtp', label: 'mtp · 0.55B', color: '#D97757' },
];

// =============================================================================
// ZERO-LAG HI-DPI WEBGL SPRITE LABEL FACTORY
// Rendered directly inside the Three.js scene graph -> 0.000ms drag latency!
// =============================================================================
function createPillSprite(
  mainText: string,
  subText: string | undefined,
  accentHex: string,
  highlighted: boolean
): { sprite: THREE.Sprite; tex: THREE.CanvasTexture; mat: THREE.SpriteMaterial } {
  const scale = 4; // 4× Retina crispness
  const fontMain = `600 ${13 * scale}px "JetBrains Mono", "Inter", sans-serif`;
  const fontSub = `500 ${11 * scale}px "JetBrains Mono", monospace`;

  const measureCanvas = document.createElement('canvas');
  const mctx = measureCanvas.getContext('2d')!;
  mctx.font = fontMain;
  const wMain = mctx.measureText(mainText).width;
  mctx.font = fontSub;
  const wSub = subText ? mctx.measureText(subText).width + 10 * scale : 0;

  const padX = 12 * scale;
  const dotW = 10 * scale;
  const h = 28 * scale;
  const w = Math.ceil(padX * 2 + dotW + wMain + wSub);

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  // Rounded frosted pill backdrop
  const r = 7 * scale;
  ctx.beginPath();
  ctx.roundRect(scale, scale, w - 2 * scale, h - 2 * scale, r);
  ctx.fillStyle = highlighted ? 'rgba(18, 23, 34, 0.96)' : 'rgba(10, 12, 18, 0.88)';
  ctx.fill();
  ctx.lineWidth = (highlighted ? 1.8 : 1.1) * scale;
  ctx.strokeStyle = highlighted ? 'rgba(244, 241, 234, 0.72)' : `${accentHex}75`;
  ctx.stroke();

  // Accent dot
  ctx.beginPath();
  ctx.arc(padX + 2.5 * scale, h / 2, 3 * scale, 0, Math.PI * 2);
  ctx.fillStyle = accentHex;
  ctx.fill();

  // Main label text
  ctx.textBaseline = 'middle';
  ctx.font = fontMain;
  ctx.fillStyle = '#F4F1EA';
  ctx.fillText(mainText, padX + dotW, h / 2 + 0.5 * scale);

  // Sub label text (param count / shape)
  if (subText) {
    ctx.font = fontSub;
    ctx.fillStyle = highlighted ? accentHex : '#94A3B8';
    ctx.fillText(subText, padX + dotW + wMain + 8 * scale, h / 2 + 0.5 * scale);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;

  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthTest: false,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  // Generous crisp world height so full-chain overview stays super legible
  const worldH = 0.78;
  sprite.scale.set(worldH * (w / h), worldH, 1);
  sprite.renderOrder = 20;

  return { sprite, tex, mat };
}

interface QwenChain3DProps {
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  traceMode: boolean;
  isPlaying: boolean;
  resetSignal: number;
}

export default function QwenChain3D({
  selectedId,
  onSelect,
  traceMode,
  isPlaying,
  resetSignal,
}: QwenChain3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [webglError, setWebglError] = useState(false);

  const stateRef = useRef({
    selectedId,
    hoveredId,
    traceMode,
    isPlaying,
    onSelect,
  });
  stateRef.current = {
    selectedId,
    hoveredId,
    traceMode,
    isPlaying,
    onSelect,
  };

  const resetRef = useRef(0);
  useEffect(() => {
    resetRef.current = resetSignal;
  }, [resetSignal]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglError(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();

    // Compute exact vertical bounds of our top-to-bottom chain
    const bounds = new THREE.Box3();
    QWEN35_CHAIN_NODES.forEach((n) => {
      const p = new THREE.Vector3(...n.pos);
      const half = new THREE.Vector3(n.size[0] / 2, n.size[1] / 2, n.size[2] / 2);
      bounds.expandByPoint(p.clone().add(half));
      bounds.expandByPoint(p.clone().sub(half));
    });
    const center = bounds.getCenter(new THREE.Vector3());
    const span = bounds.getSize(new THREE.Vector3());

    const camera = new THREE.PerspectiveCamera(
      34,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.1,
      240
    );
    // Exact trigonometric distance so 100% of the vertical chain fits cleanly with 10% top/bottom breathing room
    const halfFovRad = THREE.MathUtils.degToRad(34 / 2);
    const fitDist = (span.y * 1.12) / (2 * Math.tan(halfFovRad));
    const DEFAULT_TARGET = new THREE.Vector3(0.25, center.y, 0);
    const DEFAULT_CAM = new THREE.Vector3(
      fitDist * 0.26,
      center.y + fitDist * 0.05,
      fitDist * 1.0
    );
    camera.position.copy(DEFAULT_CAM);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enablePan = true; // Allow panning smoothly up & down the tall vertical chain!
    controls.screenSpacePanning = true;
    controls.target.copy(DEFAULT_TARGET);
    controls.minDistance = 8;
    controls.maxDistance = 72;

    // Clean studio lights
    scene.add(new THREE.HemisphereLight(0xd8e2ff, 0x161420, 0.95));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.3);
    keyLight.position.set(10, 18, 18);
    scene.add(keyLight);
    const rimLight = new THREE.PointLight(0xd97757, 1.4, 55);
    rimLight.position.set(-14, center.y, 10);
    scene.add(rimLight);

    // Subtle back engineering grid plane
    const gridSize = Math.ceil(span.y + 8);
    const backGrid = new THREE.GridHelper(gridSize, 26, 0x1b2230, 0x11151d);
    backGrid.rotation.x = Math.PI / 2;
    backGrid.position.set(0, center.y, -2.5);
    const gMats = Array.isArray(backGrid.material) ? backGrid.material : [backGrid.material];
    gMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.28;
    });
    scene.add(backGrid);

    const disposableTextures: THREE.Texture[] = [];

    // =========================================================================
    // 1. SUBTLE GROUP BRACKETS AROUND BLOCK 0..3 (WITH ZERO-LAG SPRITE HEADERS)
    // =========================================================================
    QWEN35_CHAIN_GROUPS.forEach((g) => {
      const col = new THREE.Color(g.color);
      const minX = -2.45;
      const maxX = 3.15;
      const z = -1.45;

      const plane = new THREE.Mesh(
        new THREE.PlaneGeometry(maxX - minX, g.maxY - g.minY),
        new THREE.MeshBasicMaterial({
          color: col,
          transparent: true,
          opacity: 0.032,
          depthWrite: false,
        })
      );
      plane.position.set((minX + maxX) / 2, (g.minY + g.maxY) / 2, z - 0.02);
      scene.add(plane);

      const outlinePts = [
        new THREE.Vector3(minX, g.maxY, z),
        new THREE.Vector3(maxX, g.maxY, z),
        new THREE.Vector3(maxX, g.minY, z),
        new THREE.Vector3(minX, g.minY, z),
        new THREE.Vector3(minX, g.maxY, z),
      ];
      scene.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(outlinePts),
          new THREE.LineBasicMaterial({
            color: col,
            transparent: true,
            opacity: 0.34,
          })
        )
      );

      // Block header Sprite glued cleanly to the top-right corner of the frame
      const { sprite, tex } = createPillSprite(g.title, g.badge, g.color, false);
      disposableTextures.push(tex);
      sprite.position.set(maxX + sprite.scale.x / 2 + 0.35, g.maxY - 0.25, 0);
      scene.add(sprite);
    });

    // =========================================================================
    // 2. PARAMETER-PROPORTIONAL 3D BLOCKS (V ∝ P) + ZERO-LAG SPRITE LABELS
    // =========================================================================
    interface NodeVis {
      info: ChainNodeInfo;
      fillMat: THREE.MeshStandardMaterial;
      haloMat: THREE.LineBasicMaterial;
      baseOpacity: number;
      spriteNormal?: THREE.Sprite;
      spriteHighlight?: THREE.Sprite;
    }

    const nodeMap = new Map<string, ChainNodeInfo>();
    QWEN35_CHAIN_NODES.forEach((n) => nodeMap.set(n.id, n));

    const pickables: THREE.Object3D[] = [];
    const nodeVisMap = new Map<string, NodeVis>();

    QWEN35_CHAIN_NODES.forEach((info) => {
      const grp = new THREE.Group();
      grp.position.set(...info.pos);
      const [w, h, d] = info.size;
      const col = new THREE.Color(info.color);

      // Invisible hit-box for easy click selection
      const hit = new THREE.Mesh(
        new THREE.BoxGeometry(Math.max(w, 0.7) + 0.16, Math.max(h, 0.32) + 0.14, Math.max(d, 0.6) + 0.16),
        new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })
      );
      hit.userData = { nodeId: info.id };
      grp.add(hit);
      pickables.push(hit);

      let baseOpacity = 0.84;
      if (info.kind === 'io') baseOpacity = 0.22;
      if (info.kind === 'norm') baseOpacity = 0.52;

      const fillMat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: info.kind === 'add' ? 0.36 : 0.15,
        transparent: true,
        opacity: baseOpacity,
        roughness: 0.36,
        metalness: 0.12,
        depthWrite: baseOpacity > 0.55,
      });

      const edgeMat = new THREE.LineBasicMaterial({
        color: col,
        transparent: true,
        opacity: info.kind === 'io' ? 0.95 : 0.55,
      });

      if (info.kind === 'add') {
        grp.add(new THREE.Mesh(new THREE.SphereGeometry(0.14, 14, 14), fillMat));
      } else if (info.kind === 'repeat') {
        // Horizontal stacked plates inside the vertical chain representing ×14 repeated macro-blocks
        const plateCount = 6;
        for (let p = 0; p < plateCount; p++) {
          const offsetY = h / 2 - (p / (plateCount - 1)) * h;
          const plate = new THREE.Mesh(new THREE.BoxGeometry(w, 0.14, d), fillMat);
          plate.position.y = offsetY;
          grp.add(plate);
        }
        grp.add(
          new THREE.LineSegments(
            new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 0.08, h + 0.14, d + 0.08)),
            edgeMat
          )
        );
      } else {
        const geom = new THREE.BoxGeometry(w, h, d);
        grp.add(new THREE.Mesh(geom, fillMat));
        grp.add(new THREE.LineSegments(new THREE.EdgesGeometry(geom), edgeMat));
      }

      // Selection halo
      const haloMat = new THREE.LineBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
      });
      grp.add(
        new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 0.18, h + 0.14, d + 0.18)),
          haloMat
        )
      );

      // Attach Zero-Lag Hi-DPI WebGL Sprite Label directly inside this node's 3D Group!
      let spriteNormal: THREE.Sprite | undefined;
      let spriteHighlight: THREE.Sprite | undefined;
      if (info.label) {
        const norm = createPillSprite(info.label, info.subLabel, info.color, false);
        const hi = createPillSprite(info.label, info.subLabel, info.color, true);
        disposableTextures.push(norm.tex, hi.tex);

        const isMtp = info.kind === 'mtp';
        const labelX = isMtp
          ? w / 2 + norm.sprite.scale.x / 2 + 0.35
          : -(w / 2 + norm.sprite.scale.x / 2 + 0.45);

        norm.sprite.position.set(labelX, 0, 0);
        hi.sprite.position.set(labelX, 0, 0);
        hi.sprite.visible = false;

        // Make sprites clickable too!
        norm.sprite.userData = { nodeId: info.id };
        hi.sprite.userData = { nodeId: info.id };
        pickables.push(norm.sprite, hi.sprite);

        grp.add(norm.sprite, hi.sprite);

        // Delicate leader line welding the label to the block edge
        const tickStart = isMtp ? w / 2 : -w / 2;
        const tickEnd = isMtp ? tickStart + 0.32 : tickStart - 0.4;
        grp.add(
          new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([
              new THREE.Vector3(tickStart, 0, 0),
              new THREE.Vector3(tickEnd, 0, 0),
            ]),
            new THREE.LineBasicMaterial({
              color: col,
              transparent: true,
              opacity: 0.45,
            })
          )
        );

        spriteNormal = norm.sprite;
        spriteHighlight = hi.sprite;
      }

      scene.add(grp);
      nodeVisMap.set(info.id, {
        info,
        fillMat,
        haloMat,
        baseOpacity,
        spriteNormal,
        spriteHighlight,
      });
    });

    // =========================================================================
    // 3. TOP-TO-BOTTOM FLOW EDGES + RIGHT-SIDE RESIDUAL ARCS + PARTICLES
    // =========================================================================
    interface EdgeVis {
      info: ChainEdgeInfo;
      curve: THREE.Curve<THREE.Vector3>;
      lineMat: THREE.LineBasicMaterial | THREE.LineDashedMaterial;
      coneMat: THREE.MeshBasicMaterial;
      particle: THREE.Mesh;
      pMat: THREE.MeshBasicMaterial;
      phase: number;
    }

    const edgeVisList: EdgeVis[] = [];
    const coneGeom = new THREE.ConeGeometry(0.08, 0.22, 10);
    const dotGeom = new THREE.SphereGeometry(0.055, 8, 8);
    const upVec = new THREE.Vector3(0, 1, 0);

    QWEN35_CHAIN_EDGES.forEach((edge, idx) => {
      const src = nodeMap.get(edge.from);
      const tgt = nodeMap.get(edge.to);
      if (!src || !tgt) return;

      const pA = new THREE.Vector3(...src.pos);
      const pB = new THREE.Vector3(...tgt.pos);
      let curve: THREE.Curve<THREE.Vector3>;

      if (edge.kind === 'residual') {
        // Silky semicircular residual arc looping cleanly out to the RIGHT (+X)
        const start = new THREE.Vector3(pA.x + src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x + tgt.size[0] / 2, pB.y, pB.z);
        const outX = edge.arcOutX ?? 2.2;
        curve = new THREE.CubicBezierCurve3(
          start,
          new THREE.Vector3(outX, start.y, start.z),
          new THREE.Vector3(outX, end.y, end.z),
          end
        );
      } else if (edge.kind === 'reuse') {
        // Dashed golden weight-reuse line from MTP -> Shared LM Head
        const start = new THREE.Vector3(pA.x - src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x + tgt.size[0] / 2, pB.y, pB.z);
        curve = new THREE.LineCurve3(start, end);
      } else if (Math.abs(pA.x - pB.x) > 0.5) {
        // Branch from Final Norm -> right-side MTP
        const start = new THREE.Vector3(pA.x + src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x, pB.y + tgt.size[1] / 2, pB.z);
        curve = new THREE.QuadraticBezierCurve3(
          start,
          new THREE.Vector3(end.x, start.y, start.z),
          end
        );
      } else {
        // Pure straight Top-to-Bottom main vertical chain
        const start = new THREE.Vector3(pA.x, pA.y - src.size[1] / 2, pA.z);
        const end = new THREE.Vector3(pB.x, pB.y + tgt.size[1] / 2, pB.z);
        curve = new THREE.LineCurve3(start, end);
      }

      const hex =
        edge.kind === 'residual'
          ? 0xd6b4fc
          : edge.kind === 'reuse'
          ? 0xe8b866
          : 0x67c1df;

      const pts = curve.getPoints(edge.kind === 'residual' ? 28 : 12);
      const lineGeom = new THREE.BufferGeometry().setFromPoints(pts);

      let lineMat: THREE.LineBasicMaterial | THREE.LineDashedMaterial;
      let lineObj: THREE.Line;
      if (edge.kind === 'reuse') {
        lineMat = new THREE.LineDashedMaterial({
          color: hex,
          dashSize: 0.18,
          gapSize: 0.12,
          transparent: true,
          opacity: 0.88,
        });
        lineObj = new THREE.Line(lineGeom, lineMat);
        lineObj.computeLineDistances();
      } else {
        lineMat = new THREE.LineBasicMaterial({
          color: hex,
          transparent: true,
          opacity: edge.kind === 'residual' ? 0.52 : 0.7,
        });
        lineObj = new THREE.Line(lineGeom, lineMat);
      }
      scene.add(lineObj);

      // Crisp 3D downward / directional Cone Arrowhead
      const endPt = pts[pts.length - 1];
      const tangent = curve.getTangent(0.985).normalize();
      const coneMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity: 0.88,
      });
      const cone = new THREE.Mesh(coneGeom, coneMat);
      cone.position.copy(endPt).addScaledVector(tangent, -0.1);
      cone.quaternion.setFromUnitVectors(upVec, tangent);
      scene.add(cone);

      const pMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity: 0.92,
      });
      const particle = new THREE.Mesh(dotGeom, pMat);
      scene.add(particle);

      edgeVisList.push({
        info: edge,
        curve,
        lineMat,
        coneMat,
        particle,
        pMat,
        phase: (idx * 0.19) % 1,
      });
    });

    // =========================================================================
    // 4. RAYCASTER CLICK & HOVER
    // =========================================================================
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPt = { x: 0, y: 0 };

    const getHit = (cx: number, cy: number): string | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((cx - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((cy - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      return hits.length > 0 ? (hits[0].object.userData.nodeId as string) : null;
    };

    const onDown = (e: PointerEvent) => {
      downPt = { x: e.clientX, y: e.clientY };
    };
    const onUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downPt.x, e.clientY - downPt.y) < 6) {
        const hit = getHit(e.clientX, e.clientY);
        stateRef.current.onSelect(hit);
      }
    };
    const onMove = (e: PointerEvent) => {
      const hit = getHit(e.clientX, e.clientY);
      setHoveredId(hit);
      renderer.domElement.style.cursor = hit ? 'pointer' : 'grab';
    };

    renderer.domElement.addEventListener('pointerdown', onDown);
    renderer.domElement.addEventListener('pointerup', onUp);
    renderer.domElement.addEventListener('pointermove', onMove);

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = container.clientWidth;
      const h = Math.max(container.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    // =========================================================================
    // 5. 60FPS RENDER LOOP (ZERO-LAG WEBGL SPRITES!)
    // =========================================================================
    const clock = new THREE.Clock();
    let playT = 0;
    let animId = 0;
    let lastReset = resetRef.current;
    let resetting = false;

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const dt = Math.min(clock.getDelta(), 0.05);
      const { selectedId: sel, hoveredId: hov, traceMode: trace, isPlaying: playing } =
        stateRef.current;

      if (playing) playT += dt;

      if (resetRef.current !== lastReset) {
        lastReset = resetRef.current;
        resetting = true;
      }
      if (resetting) {
        camera.position.lerp(DEFAULT_CAM, 0.12);
        controls.target.lerp(DEFAULT_TARGET, 0.12);
        if (camera.position.distanceTo(DEFAULT_CAM) < 0.08) resetting = false;
      }

      let focus: Set<string> | null = null;
      if (trace && sel) {
        focus = new Set([sel]);
        QWEN35_CHAIN_EDGES.forEach((e) => {
          if (e.from === sel) focus!.add(e.to);
          if (e.to === sel) focus!.add(e.from);
        });
      }

      nodeVisMap.forEach((nv, id) => {
        const isSel = id === sel;
        const isHov = id === hov;
        const muted = focus !== null && !focus.has(id);
        const mult = muted ? 0.18 : 1;

        nv.fillMat.opacity = THREE.MathUtils.lerp(
          nv.fillMat.opacity,
          nv.baseOpacity * mult,
          0.14
        );
        nv.fillMat.emissiveIntensity = THREE.MathUtils.lerp(
          nv.fillMat.emissiveIntensity,
          muted ? 0.02 : isSel ? 0.62 : isHov ? 0.4 : 0.15,
          0.14
        );
        nv.haloMat.opacity = THREE.MathUtils.lerp(nv.haloMat.opacity, isSel ? 0.9 : 0, 0.16);

        if (nv.spriteNormal && nv.spriteHighlight) {
          const active = isSel || isHov;
          nv.spriteNormal.visible = !active;
          nv.spriteHighlight.visible = active;
          (nv.spriteNormal.material as THREE.SpriteMaterial).opacity = muted ? 0.2 : 0.95;
          (nv.spriteHighlight.material as THREE.SpriteMaterial).opacity = 1;
        }
      });

      edgeVisList.forEach((ev) => {
        const direct = sel !== null && (ev.info.from === sel || ev.info.to === sel);
        const muted = focus !== null && !direct;
        const targetOp = muted
          ? 0.08
          : direct
          ? 0.96
          : ev.info.kind === 'residual'
          ? 0.5
          : 0.65;

        ev.lineMat.opacity = THREE.MathUtils.lerp(ev.lineMat.opacity, targetOp, 0.14);
        ev.coneMat.opacity = THREE.MathUtils.lerp(
          ev.coneMat.opacity,
          muted ? 0.1 : 0.9,
          0.14
        );

        const speed = ev.info.kind === 'residual' ? 0.36 : 0.52;
        const t = (ev.phase + playT * speed) % 1;
        ev.curve.getPointAt(t, ev.particle.position);
        ev.pMat.opacity = muted ? 0 : Math.sin(t * Math.PI) * 0.95;
      });

      controls.update();
      renderer.render(scene, camera);
    };

    animate();

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onDown);
      renderer.domElement.removeEventListener('pointerup', onUp);
      renderer.domElement.removeEventListener('pointermove', onMove);
      disposableTextures.forEach((t) => t.dispose());
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  if (webglError) {
    return (
      <div className="h-[620px] flex items-center justify-center text-[13px] text-[#9399A2]">
        当前浏览器暂不支持 WebGL 3D 渲染。
      </div>
    );
  }

  return (
    <div className="relative w-full h-[580px] sm:h-[660px] overflow-hidden select-none bg-[#08090D]">
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(ellipse at 50% 48%, rgba(227, 140, 92, 0.05) 0%, rgba(82, 199, 154, 0.04) 45%, rgba(8, 9, 13, 0) 75%)',
        }}
      />
      <div ref={containerRef} className="w-full h-full" />
    </div>
  );
}
