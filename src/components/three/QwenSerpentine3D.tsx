import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export interface AtlasNodeInfo {
  id: string;
  title: string;
  miniLabel?: string;
  kind: 'io' | 'embed' | 'norm' | 'gdn' | 'attn' | 'moe' | 'add' | 'repeat' | 'lm' | 'mtp';
  pos: [number, number, number];
  size: [number, number, number]; // [w(X), h(Y), d(Z)] standing vertical slabs!
  color: string;
  groupId?: string;
  inShape: string;
  outShape: string;
  params: string;
  summary: string;
}

export interface AtlasEdgeInfo {
  from: string;
  to: string;
  kind: 'data' | 'residual' | 'reuse';
  /** Custom Bezier control points for smooth S-turn or top residual arches */
  arcHeight?: number;
  sTurn?: boolean;
}

export interface AtlasGroupInfo {
  id: string;
  title: string;
  badge: string;
  color: string;
  minX: number;
  maxX: number;
  y: number;
}

// =============================================================================
// QWEN3.5-397B-A17B — CLEAN 2-ROW SERPENTINE STANDING-SLAB 3D ARCHITECTURE
// Mirrors m0NSYuke/model-atlas: standing vertical slabs, top residual arcs,
// minimal labels above blocks, spacious dark studio, zero clutter.
// =============================================================================
export const QWEN35_GROUPS: AtlasGroupInfo[] = [
  {
    id: 'b0',
    title: 'Block 0 · GDN',
    badge: 'L1 · 6.5B',
    color: '#52C79A',
    minX: -5.45,
    maxX: -0.25,
    y: 1.75,
  },
  {
    id: 'b1',
    title: 'Block 1 · GDN',
    badge: 'L2 · 6.5B',
    color: '#52C79A',
    minX: 0.75,
    maxX: 5.95,
    y: 1.75,
  },
  {
    id: 'b2',
    title: 'Block 2 · GDN',
    badge: 'L3 · 6.5B',
    color: '#52C79A',
    minX: 0.75,
    maxX: 5.95,
    y: -1.85,
  },
  {
    id: 'b3',
    title: 'Block 3 · Full Attn',
    badge: 'L4 · 6.6B',
    color: '#7EA8E8',
    minX: -5.45,
    maxX: -0.25,
    y: -1.85,
  },
];

function makeBlockNodes(
  prefix: string,
  groupId: string,
  startX: number,
  dir: 1 | -1,
  y: number,
  isFullAttn: boolean,
  layerLabel: string
): { nodes: AtlasNodeInfo[]; edges: AtlasEdgeInfo[] } {
  const x = (offset: number) => startX + dir * offset;
  const mixerKind = isFullAttn ? 'attn' : 'gdn';
  const mixerColor = isFullAttn ? '#7EA8E8' : '#52C79A';

  const nodes: AtlasNodeInfo[] = [
    {
      id: `${prefix}-n1`,
      title: `${layerLabel} · Zero-Centered RMSNorm`,
      kind: 'norm',
      pos: [x(0.0), y, 0],
      size: [0.1, 1.08, 0.96],
      color: '#5EEAD4',
      groupId,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096]',
      params: '4K',
      summary: '零中心归一化，抑制混合线性注意力与深层 RL 阶段的数值漂移。',
    },
    {
      id: `${prefix}-mix`,
      title: isFullAttn
        ? `${layerLabel} · Gated Full Attention (16:1 GQA)`
        : `${layerLabel} · Gated DeltaNet (线性注意力)`,
      miniLabel: isFullAttn ? 'attn' : 'gdn',
      kind: mixerKind,
      pos: [x(0.95), y, 0],
      size: [isFullAttn ? 0.56 : 0.5, isFullAttn ? 1.26 : 1.18, 1.06],
      color: mixerColor,
      groupId,
      inShape: '[B, S, 4096]',
      outShape: isFullAttn
        ? '[B, S, 4096] · KV[B, 2, S, 256]'
        : '[B, S, 4096] · Sₜ[B, 64, 128, 128]',
      params: isFullAttn ? '~0.11B' : '~0.07B',
      summary: isFullAttn
        ? '每 4 层插入 1 层（全网仅 15 层）：32Q:2KV 极致 16:1 GQA + Sigmoid 输出门控消除 Attention Sink。'
        : '每 4 层占 3 层（全网 45 层）：维护 O(1) 恒定大小递归状态 [B, 64, 128, 128]，不随上下文长度膨胀。',
    },
    {
      id: `${prefix}-a1`,
      title: `${layerLabel} · 残差相加 (+)`,
      kind: 'add',
      pos: [x(1.88), y, 0],
      size: [0.24, 0.24, 0.24],
      color: '#CBD5E1',
      groupId,
      inShape: '2 × [B, S, 4096]',
      outShape: '[B, S, 4096]',
      params: '0',
      summary: 'Token Mixer 残差汇合点：x ← x + Mixer(RMSNorm(x))。',
    },
    {
      id: `${prefix}-n2`,
      title: `${layerLabel} · Pre-MoE RMSNorm`,
      kind: 'norm',
      pos: [x(2.65), y, 0],
      size: [0.1, 1.08, 0.96],
      color: '#5EEAD4',
      groupId,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096]',
      params: '4K',
      summary: '稀疏 MoE 前馈层入口归一化。',
    },
    {
      id: `${prefix}-moe`,
      title: `${layerLabel} · 512 专家细粒度 MoE`,
      miniLabel: 'moe',
      kind: 'moe',
      pos: [x(3.6), y, 0],
      size: [0.54, 1.18, 1.06],
      color: '#E38C5C',
      groupId,
      inShape: '[B, S, 4096]',
      outShape: '[B, S, 4096] (Top-10+1, d_ff=1024)',
      params: '6.45B (0.14B active)',
      summary: '每层配对 512 路由专家（Top-10 激活）+ 1 共享专家，激活比仅 ~4.3%，需 EP 专家并行与通信隐藏。',
    },
    {
      id: `${prefix}-a2`,
      title: `${layerLabel} · 残差相加 (+)`,
      kind: 'add',
      pos: [x(4.52), y, 0],
      size: [0.24, 0.24, 0.24],
      color: '#CBD5E1',
      groupId,
      inShape: '2 × [B, S, 4096]',
      outShape: '[B, S, 4096]',
      params: '0',
      summary: 'MoE 残差汇合点：x ← x + MoE(RMSNorm(x))，输出流向下一层。',
    },
  ];

  const edges: AtlasEdgeInfo[] = [
    { from: `${prefix}-n1`, to: `${prefix}-mix`, kind: 'data' },
    { from: `${prefix}-mix`, to: `${prefix}-a1`, kind: 'data' },
    { from: `${prefix}-n1`, to: `${prefix}-a1`, kind: 'residual', arcHeight: 1.02 },
    { from: `${prefix}-a1`, to: `${prefix}-n2`, kind: 'data' },
    { from: `${prefix}-n2`, to: `${prefix}-moe`, kind: 'data' },
    { from: `${prefix}-moe`, to: `${prefix}-a2`, kind: 'data' },
    { from: `${prefix}-n2`, to: `${prefix}-a2`, kind: 'residual', arcHeight: 1.02 },
  ];

  return { nodes, edges };
}

const b0 = makeBlockNodes('b0', 'b0', -5.1, 1, 1.75, false, 'L1');
const b1 = makeBlockNodes('b1', 'b1', 1.1, 1, 1.75, false, 'L2');
const b2 = makeBlockNodes('b2', 'b2', 5.6, -1, -1.85, false, 'L3');
const b3 = makeBlockNodes('b3', 'b3', -0.6, -1, -1.85, true, 'L4');

export const QWEN35_NODES: AtlasNodeInfo[] = [
  // Row 1 Start (Top-Left)
  {
    id: 'input',
    title: '输入 Token IDs',
    miniLabel: '输入',
    kind: 'io',
    pos: [-7.55, 1.75, 0],
    size: [0.18, 1.04, 0.92],
    color: '#7DD3FC',
    inShape: '[B, S]',
    outShape: '[B, S]',
    params: '0',
    summary: '离散输入序列（词表大小 248,320，高压缩率有效缩短上下文 S）。',
  },
  {
    id: 'embed',
    title: 'Token Embedding',
    miniLabel: 'emb',
    kind: 'embed',
    pos: [-6.4, 1.75, 0],
    size: [0.3, 1.24, 1.02],
    color: '#E879A9',
    inShape: '[B, S]',
    outShape: '[B, S, 4096]',
    params: '1.02B',
    summary: '词嵌入矩阵 [248320 × 4096]，将输入映射到 4,096 维主干残差流。',
  },
  ...b0.nodes,
  ...b1.nodes,
  ...b2.nodes,
  ...b3.nodes,
  // Row 2 End (Bottom-Left)
  {
    id: 'repeat-14',
    title: '×14 相同 3:1 宏块 (L5–L60)',
    miniLabel: '×14 (56层)',
    kind: 'repeat',
    pos: [-6.35, -1.85, 0],
    size: [0.68, 1.24, 1.06],
    color: '#818CF8',
    inShape: '[B, S, 4096]',
    outShape: '[B, S, 4096]',
    params: '368.2B (92.7%)',
    summary: '右侧展示的 L1–L4（3 GDN + 1 Full Attn）宏块在整网重复 15 遍，构成完整 60 层主干（45 GDN + 15 Full Attn）。',
  },
  {
    id: 'final-norm',
    title: 'Final Zero-Centered RMSNorm',
    kind: 'norm',
    pos: [-7.25, -1.85, 0],
    size: [0.1, 1.08, 0.96],
    color: '#5EEAD4',
    inShape: '[B, S, 4096]',
    outShape: 'hₜ: [B, S, 4096]',
    params: '4K',
    summary: '第 60 层末端归一化，输出 hₜ 同时供给 LM Head 与下方 MTP 投机分支。',
  },
  {
    id: 'lm-head',
    title: 'LM Head (Vocab Classifier)',
    miniLabel: 'LM Head',
    kind: 'lm',
    pos: [-8.05, -1.85, 0],
    size: [0.28, 1.38, 1.08],
    color: '#E8B866',
    inShape: '[B, S, 4096]',
    outShape: '[B, S, 248320]',
    params: '1.02B',
    summary: '线性投影至 248,320 维词表输出主预测 xₜ₊₁；同时被下方 MTP 分支复用权重。',
  },
  {
    id: 'output',
    title: '输出 Logits (xₜ₊₁)',
    miniLabel: '输出',
    kind: 'io',
    pos: [-8.95, -1.85, 0],
    size: [0.18, 1.08, 0.94],
    color: '#7DD3FC',
    inShape: '[B, S, 248320]',
    outShape: '[B, S, 248320]',
    params: '0',
    summary: '采样生成下一 Token xₜ₊₁。',
  },
  {
    id: 'mtp',
    title: 'MTP 投机解码分支 (复用 LM Head)',
    miniLabel: 'mtp',
    kind: 'mtp',
    pos: [-7.25, -3.55, 0],
    size: [0.46, 0.78, 0.88],
    color: '#D97757',
    inShape: 'Concat[hₜ, Emb(xₜ₊₁)] [B,1,8192]',
    outShape: '[B, 1, 4096] → Shared LM Head',
    params: '轻量 MTP 层',
    summary: '拼接 hₜ 与 xₜ₊₁ 嵌入（8192→4096）经单层轻量块后，沿金色虚线复用 LM Head 并行预测 xₜ₊₂，显著拉高 Decode 算术强度。',
  },
];

export const QWEN35_EDGES: AtlasEdgeInfo[] = [
  { from: 'input', to: 'embed', kind: 'data' },
  { from: 'embed', to: 'b0-n1', kind: 'data' },
  ...b0.edges,
  { from: 'b0-a2', to: 'b1-n1', kind: 'data' },
  ...b1.edges,
  // Smooth S-Turn U-bend from Row 1 Right -> Row 2 Right
  { from: 'b1-a2', to: 'b2-n1', kind: 'data', sTurn: true },
  ...b2.edges,
  { from: 'b2-a2', to: 'b3-n1', kind: 'data' },
  ...b3.edges,
  { from: 'b3-a2', to: 'repeat-14', kind: 'data' },
  { from: 'repeat-14', to: 'final-norm', kind: 'data' },
  { from: 'final-norm', to: 'lm-head', kind: 'data' },
  { from: 'lm-head', to: 'output', kind: 'data' },
  // MTP branch from Final Norm -> MTP -> dashed reuse back into LM Head
  { from: 'final-norm', to: 'mtp', kind: 'data' },
  { from: 'mtp', to: 'lm-head', kind: 'reuse' },
];

export const TENSOR_JOURNEY = [
  { nodeId: 'input', label: 'B×S', color: '#7DD3FC' },
  { nodeId: 'embed', label: 'B×S×4096', color: '#E879A9' },
  { nodeId: 'b0-mix', label: 'GDN Sₜ: B×64×128²', color: '#52C79A' },
  { nodeId: 'b0-moe', label: 'MoE 512E→4096', color: '#E38C5C' },
  { nodeId: 'b3-mix', label: 'Attn KV: B×2×S×256', color: '#7EA8E8' },
  { nodeId: 'repeat-14', label: '×14 宏块 (60L)', color: '#818CF8' },
  { nodeId: 'lm-head', label: 'B×S×248320', color: '#E8B866' },
  { nodeId: 'mtp', label: 'MTP 8192→4096', color: '#D97757' },
];

interface QwenSerpentine3DProps {
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  traceMode: boolean;
  isPlaying: boolean;
  resetSignal: number;
}

function buildRoundedFrame(
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  z: number,
  r = 0.24
): THREE.Vector3[] {
  const pts: THREE.Vector3[] = [];
  const corners: [number, number, number][] = [
    [maxX - r, maxY - r, 0],
    [minX + r, maxY - r, Math.PI / 2],
    [minX + r, minY + r, Math.PI],
    [maxX - r, minY + r, Math.PI * 1.5],
  ];
  for (const [cx, cy, start] of corners) {
    for (let s = 0; s <= 5; s++) {
      const a = start + (s / 5) * (Math.PI / 2);
      pts.push(new THREE.Vector3(cx + Math.cos(a) * r, cy + Math.sin(a) * r, z));
    }
  }
  pts.push(pts[0].clone());
  return pts;
}

export default function QwenSerpentine3D({
  selectedId,
  onSelect,
  traceMode,
  isPlaying,
  resetSignal,
}: QwenSerpentine3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const labelEls = useRef<Record<string, HTMLButtonElement | null>>({});
  const groupEls = useRef<Record<string, HTMLDivElement | null>>({});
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
    renderer.toneMappingExposure = 1.12;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();

    const camera = new THREE.PerspectiveCamera(
      32,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.1,
      140
    );
    const DEFAULT_TARGET = new THREE.Vector3(-1.35, -0.35, 0);
    const DEFAULT_CAM = new THREE.Vector3(-1.85, 2.35, 19.8);
    camera.position.copy(DEFAULT_CAM);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.target.copy(DEFAULT_TARGET);
    controls.minDistance = 8.5;
    controls.maxDistance = 32;
    controls.maxPolarAngle = Math.PI * 0.65;
    controls.minPolarAngle = Math.PI * 0.16;

    // Studio lighting matching Model Atlas dark luminous pastels
    scene.add(new THREE.HemisphereLight(0xd8e2ff, 0x161420, 0.95));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.25);
    keyLight.position.set(6, 12, 14);
    scene.add(keyLight);
    const rimLight = new THREE.PointLight(0xd97757, 1.3, 35);
    rimLight.position.set(-10, -4, 8);
    scene.add(rimLight);

    // Subtle floor grid far below so the serpentine diagram floats cleanly
    const floorGrid = new THREE.GridHelper(32, 32, 0x1b2230, 0x11151d);
    floorGrid.position.set(-1.2, -4.55, 0);
    const gMats = Array.isArray(floorGrid.material) ? floorGrid.material : [floorGrid.material];
    gMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.32;
    });
    scene.add(floorGrid);

    // =========================================================================
    // 1. SUBTLE ROUNDED GROUP FRAMES AROUND EACH TRANSFORMER BLOCK
    // =========================================================================
    const groupAnchors: Record<string, THREE.Vector3> = {};
    QWEN35_GROUPS.forEach((g) => {
      const minY = g.y - 0.95;
      const maxY = g.y + 1.18;
      const z = -0.68;
      const col = new THREE.Color(g.color);

      const bg = new THREE.Mesh(
        new THREE.PlaneGeometry(g.maxX - g.minX, maxY - minY),
        new THREE.MeshBasicMaterial({
          color: col,
          transparent: true,
          opacity: 0.035,
          depthWrite: false,
        })
      );
      bg.position.set((g.minX + g.maxX) / 2, (minY + maxY) / 2, z - 0.02);
      scene.add(bg);

      const pts = buildRoundedFrame(g.minX, g.maxX, minY, maxY, z, 0.24);
      const outline = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({
          color: col,
          transparent: true,
          opacity: 0.35,
        })
      );
      scene.add(outline);
      groupAnchors[g.id] = new THREE.Vector3(g.minX + 0.14, maxY + 0.08, z);
    });

    // =========================================================================
    // 2. STANDING VERTICAL 3D SLABS (Model Atlas LayerGlyph style)
    // =========================================================================
    interface NodeVis {
      info: AtlasNodeInfo;
      fillMat: THREE.MeshStandardMaterial;
      edgeMat: THREE.LineBasicMaterial;
      haloMat: THREE.LineBasicMaterial;
      baseOpacity: number;
    }

    const nodeMap = new Map<string, AtlasNodeInfo>();
    QWEN35_NODES.forEach((n) => nodeMap.set(n.id, n));

    const pickables: THREE.Object3D[] = [];
    const nodeVisMap = new Map<string, NodeVis>();

    QWEN35_NODES.forEach((info) => {
      const grp = new THREE.Group();
      grp.position.set(...info.pos);
      const [w, h, d] = info.size;
      const col = new THREE.Color(info.color);

      // Generous invisible hit box for effortless clicking
      const hit = new THREE.Mesh(
        new THREE.BoxGeometry(Math.max(w, 0.45) + 0.12, Math.max(h, 0.5) + 0.12, d + 0.12),
        new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })
      );
      hit.userData = { nodeId: info.id };
      grp.add(hit);
      pickables.push(hit);

      let baseOpacity = 0.84;
      if (info.kind === 'io') baseOpacity = 0.18;
      if (info.kind === 'norm') baseOpacity = 0.48;

      const fillMat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: info.kind === 'add' ? 0.35 : 0.15,
        transparent: true,
        opacity: baseOpacity,
        roughness: 0.36,
        metalness: 0.12,
        depthWrite: baseOpacity > 0.55,
      });

      const edgeMat = new THREE.LineBasicMaterial({
        color: col,
        transparent: true,
        opacity: info.kind === 'io' ? 0.95 : 0.52,
      });

      if (info.kind === 'add') {
        const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.13, 14, 14), fillMat);
        grp.add(sphere);
      } else if (info.kind === 'repeat') {
        // Multi-plate visual stack representing ×14 repeated macro-blocks (56 layers)
        const plateCount = 4;
        for (let p = 0; p < plateCount; p++) {
          const offsetX = -w / 2 + (p / (plateCount - 1)) * w;
          const plate = new THREE.Mesh(
            new THREE.BoxGeometry(0.09, h, d),
            fillMat
          );
          plate.position.x = offsetX;
          grp.add(plate);
        }
        const outerEdges = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 0.12, h, d)),
          edgeMat
        );
        grp.add(outerEdges);
      } else {
        const geom = new THREE.BoxGeometry(w, h, d);
        grp.add(new THREE.Mesh(geom, fillMat));
        grp.add(new THREE.LineSegments(new THREE.EdgesGeometry(geom), edgeMat));
      }

      // Selection white wireframe halo
      const haloMat = new THREE.LineBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
      });
      const halo = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 0.16, h + 0.16, d + 0.16)),
        haloMat
      );
      grp.add(halo);

      scene.add(grp);
      nodeVisMap.set(info.id, { info, fillMat, edgeMat, haloMat, baseOpacity });
    });

    // =========================================================================
    // 3. FLOW EDGES + TOP RESIDUAL ARCS + FLOWING PARTICLES
    // =========================================================================
    interface EdgeVis {
      info: AtlasEdgeInfo;
      curve: THREE.Curve<THREE.Vector3>;
      lineMat: THREE.LineBasicMaterial | THREE.LineDashedMaterial;
      particle: THREE.Mesh;
      pMat: THREE.MeshBasicMaterial;
      phase: number;
    }

    const edgeVisList: EdgeVis[] = [];
    const dotGeom = new THREE.SphereGeometry(0.042, 8, 8);

    QWEN35_EDGES.forEach((edge, idx) => {
      const src = nodeMap.get(edge.from);
      const tgt = nodeMap.get(edge.to);
      if (!src || !tgt) return;

      const pA = new THREE.Vector3(...src.pos);
      const pB = new THREE.Vector3(...tgt.pos);
      let curve: THREE.Curve<THREE.Vector3>;

      if (edge.sTurn) {
        // Graceful S-turn U-bend on the right from Row 1 -> Row 2!
        const start = new THREE.Vector3(pA.x + 0.14, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x + 0.08, pB.y, pB.z);
        curve = new THREE.CubicBezierCurve3(
          start,
          new THREE.Vector3(start.x + 1.55, start.y, start.z),
          new THREE.Vector3(end.x + 1.75, end.y, end.z),
          end
        );
      } else if (edge.kind === 'residual') {
        // Silky semicircular residual arc looping OVER THE TOP of the blocks!
        const start = new THREE.Vector3(pA.x, pA.y + 0.08, pA.z);
        const end = new THREE.Vector3(pB.x, pB.y + 0.12, pB.z);
        const h = edge.arcHeight ?? 1.0;
        curve = new THREE.CubicBezierCurve3(
          start,
          new THREE.Vector3(start.x, start.y + h, start.z),
          new THREE.Vector3(end.x, end.y + h, end.z),
          end
        );
      } else if (edge.kind === 'reuse') {
        // Dashed golden weight-reuse arc from MTP -> Shared LM Head
        const start = new THREE.Vector3(pA.x - src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x, pB.y - tgt.size[1] / 2, pB.z);
        curve = new THREE.QuadraticBezierCurve3(
          start,
          new THREE.Vector3(end.x, start.y, start.z),
          end
        );
      } else if (Math.abs(pA.x - pB.x) < 0.15) {
        // Vertical branch (Final Norm -> MTP)
        const start = new THREE.Vector3(pA.x, pA.y - src.size[1] / 2, pA.z);
        const end = new THREE.Vector3(pB.x, pB.y + tgt.size[1] / 2, pB.z);
        curve = new THREE.LineCurve3(start, end);
      } else {
        // Clean horizontal flow along row (Left->Right on Row 1, Right->Left on Row 2)
        const dir = pB.x >= pA.x ? 1 : -1;
        const start = new THREE.Vector3(pA.x + dir * (src.size[0] / 2), pA.y, pA.z);
        const end = new THREE.Vector3(pB.x - dir * (tgt.size[0] / 2), pB.y, pB.z);
        curve = new THREE.LineCurve3(start, end);
      }

      const hex =
        edge.kind === 'residual'
          ? 0xd6b4fc
          : edge.kind === 'reuse'
          ? 0xe8b866
          : 0x67c1df;

      const pts = curve.getPoints(edge.sTurn || edge.kind === 'residual' ? 28 : 12);
      const lineGeom = new THREE.BufferGeometry().setFromPoints(pts);

      let lineMat: THREE.LineBasicMaterial | THREE.LineDashedMaterial;
      let lineObj: THREE.Line;
      if (edge.kind === 'reuse') {
        lineMat = new THREE.LineDashedMaterial({
          color: hex,
          dashSize: 0.15,
          gapSize: 0.1,
          transparent: true,
          opacity: 0.85,
        });
        lineObj = new THREE.Line(lineGeom, lineMat);
        lineObj.computeLineDistances();
      } else {
        lineMat = new THREE.LineBasicMaterial({
          color: hex,
          transparent: true,
          opacity: edge.kind === 'residual' ? 0.52 : 0.65,
        });
        lineObj = new THREE.Line(lineGeom, lineMat);
      }
      scene.add(lineObj);

      const pMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity: 0.9,
      });
      const particle = new THREE.Mesh(dotGeom, pMat);
      scene.add(particle);

      edgeVisList.push({
        info: edge,
        curve,
        lineMat,
        particle,
        pMat,
        phase: (idx * 0.21) % 1,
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
    // 5. ANIMATION & MINIMAL LABEL PROJECTION LOOP
    // =========================================================================
    const clock = new THREE.Clock();
    let playT = 0;
    let animId = 0;
    let lastReset = resetRef.current;
    let resetting = false;
    const proj = new THREE.Vector3();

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
        if (camera.position.distanceTo(DEFAULT_CAM) < 0.06) resetting = false;
      }

      // Compute direct trace set when trace mode is enabled
      let focus: Set<string> | null = null;
      if (trace && sel) {
        focus = new Set([sel]);
        QWEN35_EDGES.forEach((e) => {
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
          muted ? 0.02 : isSel ? 0.65 : isHov ? 0.42 : 0.16,
          0.14
        );
        nv.haloMat.opacity = THREE.MathUtils.lerp(nv.haloMat.opacity, isSel ? 0.9 : 0, 0.16);
      });

      edgeVisList.forEach((ev) => {
        const direct = sel !== null && (ev.info.from === sel || ev.info.to === sel);
        const muted = focus !== null && !direct;
        const targetOp = muted
          ? 0.08
          : direct
          ? 0.95
          : ev.info.kind === 'residual'
          ? 0.5
          : 0.62;
        ev.lineMat.opacity = THREE.MathUtils.lerp(ev.lineMat.opacity, targetOp, 0.14);

        const speed = ev.info.sTurn ? 0.25 : 0.45;
        const t = (ev.phase + playT * speed) % 1;
        ev.curve.getPointAt(t, ev.particle.position);
        ev.pMat.opacity = muted ? 0 : Math.sin(t * Math.PI) * 0.95;
      });

      controls.update();
      renderer.render(scene, camera);

      // Project ONLY minimal floating pills ABOVE blocks (zero slab occlusion!)
      const w = container.clientWidth;
      const h = container.clientHeight;

      QWEN35_NODES.forEach((n) => {
        const el = labelEls.current[n.id];
        if (!el) return;
        const yTop = n.pos[1] + n.size[1] / 2 + (n.kind === 'mtp' ? -n.size[1] - 0.34 : 0.34);
        proj.set(n.pos[0], yTop, n.pos[2]).project(camera);
        if (proj.z > 1) {
          el.style.visibility = 'hidden';
        } else {
          el.style.visibility = 'visible';
          const sx = (proj.x * 0.5 + 0.5) * w;
          const sy = (-proj.y * 0.5 + 0.5) * h;
          el.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -50%)`;
        }
      });

      QWEN35_GROUPS.forEach((g) => {
        const el = groupEls.current[g.id];
        const anchor = groupAnchors[g.id];
        if (!el || !anchor) return;
        proj.copy(anchor).project(camera);
        const sx = (proj.x * 0.5 + 0.5) * w;
        const sy = (-proj.y * 0.5 + 0.5) * h;
        el.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(0%, -100%)`;
      });
    };

    animate();

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onDown);
      renderer.domElement.removeEventListener('pointerup', onUp);
      renderer.domElement.removeEventListener('pointermove', onMove);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  if (webglError) {
    return (
      <div className="h-[520px] flex items-center justify-center text-[13px] text-[#9399A2]">
        当前浏览器暂不支持 WebGL 3D 渲染。
      </div>
    );
  }

  return (
    <div className="relative w-full h-[480px] sm:h-[540px] overflow-hidden select-none bg-[#08090D]">
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(ellipse at 50% 45%, rgba(82, 199, 154, 0.05) 0%, rgba(126, 168, 232, 0.04) 45%, rgba(8, 9, 13, 0) 75%)',
        }}
      />

      <div ref={containerRef} className="w-full h-full" />

      {/* Ultra-minimal floating micro-labels ABOVE slabs (mirrors hero-zh.jpg) */}
      <div className="absolute inset-0 pointer-events-none overflow-hidden">
        {/* Subtle Block Frame Headers */}
        {QWEN35_GROUPS.map((g) => (
          <div
            key={g.id}
            ref={(el) => {
              groupEls.current[g.id] = el;
            }}
            className="absolute top-0 left-0 px-2 py-0.5 rounded bg-[#0A0D14]/88 border text-[10px] font-mono whitespace-nowrap flex items-center gap-1.5"
            style={{ borderColor: `${g.color}4D`, color: '#E2E8F0' }}
          >
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{ backgroundColor: g.color }}
            />
            <span>{g.title}</span>
            <span className="text-[#64748B]">{g.badge}</span>
          </div>
        ))}

        {/* Tiny floating node micro-pills ONLY on key nodes (gdn, moe, attn, 输入, 输出, ×14, mtp) */}
        {QWEN35_NODES.filter((n) => n.miniLabel).map((n) => {
          const isSel = n.id === selectedId;
          const isHov = n.id === hoveredId;
          return (
            <button
              key={n.id}
              ref={(el) => {
                labelEls.current[n.id] = el;
              }}
              type="button"
              onClick={() => onSelect(n.id)}
              className={`pointer-events-auto absolute top-0 left-0 px-1.5 py-0.5 rounded font-mono text-[9.5px] whitespace-nowrap border transition-all cursor-pointer ${
                isSel || isHov
                  ? 'bg-[#111622]/95 text-[#F4F1EA] border-white/45 z-20'
                  : 'bg-[#090B10]/78 text-[#CBD5E1] border-white/[0.12] hover:border-white/30 z-10'
              }`}
            >
              {n.miniLabel}
            </button>
          );
        })}
      </div>
    </div>
  );
}
