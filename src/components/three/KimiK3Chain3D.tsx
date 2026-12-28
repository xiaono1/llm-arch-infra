import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  KIMI_K3_CHAIN_EDGES,
  KIMI_K3_CHAIN_GROUPS,
  KIMI_K3_CHAIN_NODES,
  KIMI_K3_OUTER_BRACKET,
  type KimiEdgeInfo,
  type KimiNodeInfo,
} from '../../data/kimiK3Chain';
import type { KvSimPreset } from './QwenChain3D';

/**
 * Lightweight 2× canvas sprite (zero-lag WebGL lock during orbit/pan).
 */
function createPillSprite(
  mainText: string,
  subText: string | undefined,
  accentHex: string,
  worldH = 0.62,
  emphasized = false
): { sprite: THREE.Sprite; tex: THREE.CanvasTexture; mat: THREE.SpriteMaterial } {
  const scale = 2;
  const fontMain = `600 ${16 * scale}px "JetBrains Mono", "PingFang SC", "Microsoft YaHei", sans-serif`;
  const fontSub = `500 ${12 * scale}px "JetBrains Mono", "PingFang SC", "Microsoft YaHei", sans-serif`;

  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;
  ctx.font = fontMain;
  const wMain = ctx.measureText(mainText).width;
  ctx.font = fontSub;
  const wSub = subText ? ctx.measureText(subText).width + 8 * scale : 0;

  const padX = 12 * scale;
  const dotW = 10 * scale;
  const h = 30 * scale;
  const w = Math.ceil(padX * 2 + dotW + wMain + wSub);
  canvas.width = w;
  canvas.height = h;

  const r = 7 * scale;
  ctx.beginPath();
  ctx.roundRect(scale, scale, w - 2 * scale, h - 2 * scale, r);
  ctx.fillStyle = emphasized ? 'rgba(16, 22, 32, 0.96)' : 'rgba(10, 12, 18, 0.9)';
  ctx.fill();
  ctx.lineWidth = (emphasized ? 1.6 : 1.15) * scale;
  ctx.strokeStyle = emphasized ? accentHex : `${accentHex}85`;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(padX + 2.5 * scale, h / 2, 3 * scale, 0, Math.PI * 2);
  ctx.fillStyle = accentHex;
  ctx.fill();

  ctx.textBaseline = 'middle';
  ctx.font = fontMain;
  ctx.fillStyle = '#F4F1EA';
  ctx.fillText(mainText, padX + dotW, h / 2 + 0.5 * scale);

  if (subText) {
    ctx.font = fontSub;
    ctx.fillStyle = emphasized ? accentHex : '#94A3B8';
    ctx.fillText(subText, padX + dotW + wMain + 8 * scale, h / 2 + 0.5 * scale);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;

  const mat = new THREE.SpriteMaterial({
    map: tex,
    color: 0xffffff,
    transparent: true,
    depthTest: false,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(worldH * (w / h), worldH, 1);
  sprite.renderOrder = 20;

  return { sprite, tex, mat };
}

/**
 * Generates a crisp 64×64 framed-face texture so every instanced expert cube
 * displays distinct edges on all 6 faces with zero extra draw calls.
 */
function createCubeEdgeTexture(
  fillHex: string,
  borderHex: string,
  borderPx = 7
): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = fillHex;
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = borderHex;
  ctx.lineWidth = borderPx;
  ctx.strokeRect(borderPx / 2, borderPx / 2, size - borderPx, size - borderPx);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

interface KimiK3Chain3DProps {
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  scaleByParams: boolean;
  showKvSim: boolean;
  kvPreset: KvSimPreset;
  onAutoKvStep?: (blockCount: number) => void;
  resetSignal: number;
}

export default function KimiK3Chain3D({
  selectedId,
  onSelect,
  scaleByParams,
  showKvSim,
  kvPreset,
  onAutoKvStep,
  resetSignal,
}: KimiK3Chain3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [webglError, setWebglError] = useState(false);

  // Optionally scale block volumes monotonically with real parameter counts (V ∝ P^0.24)
  const nodes = useMemo<KimiNodeInfo[]>(() => {
    if (!scaleByParams) return KIMI_K3_CHAIN_NODES;
    return KIMI_K3_CHAIN_NODES.map((n) => {
      if (n.kind === 'io' || n.kind === 'norm' || n.kind === 'attnres') return n;
      const ratio = Math.max(0.05, n.paramsB / 0.75);
      const s = Math.min(1.52, Math.max(0.76, Math.pow(ratio, 0.16)));
      return {
        ...n,
        size: [n.size[0] * s, n.size[1] * Math.min(1.38, s), n.size[2] * s] as [
          number,
          number,
          number,
        ],
      };
    });
  }, [scaleByParams]);

  const stateRef = useRef({
    selectedId,
    kvPreset,
    onSelect,
    onAutoKvStep,
  });
  stateRef.current = {
    selectedId,
    kvPreset,
    onSelect,
    onAutoKvStep,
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
        alpha: false,
        powerPreference: 'default',
      });
    } catch {
      setWebglError(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.NoToneMapping;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x08090d);

    const bounds = new THREE.Box3();
    nodes.forEach((n) => {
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
      300
    );
    const halfFovRad = THREE.MathUtils.degToRad(34 / 2);
    const fitDist = (span.y * (showKvSim ? 1.26 : 1.16)) / (2 * Math.tan(halfFovRad));
    const DEFAULT_TARGET = new THREE.Vector3(showKvSim ? 0.35 : -0.85, center.y - 1.15, 0);
    const DEFAULT_CAM = new THREE.Vector3(
      DEFAULT_TARGET.x + fitDist * 0.14,
      DEFAULT_TARGET.y + fitDist * 0.02,
      fitDist * 1.0
    );
    camera.position.copy(DEFAULT_CAM);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enablePan = true;
    controls.screenSpacePanning = true;
    controls.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.PAN,
      RIGHT: THREE.MOUSE.PAN,
    };
    controls.target.copy(DEFAULT_TARGET);
    controls.minDistance = 8;
    controls.maxDistance = 110;

    scene.add(new THREE.AmbientLight(0xdce4f0, 0.94));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.02);
    keyLight.position.set(12, 22, 22);
    scene.add(keyLight);

    const gridSize = Math.ceil(span.y + 12);
    const backGrid = new THREE.GridHelper(gridSize, 20, 0x181e2c, 0x10141c);
    backGrid.rotation.x = Math.PI / 2;
    backGrid.position.set(0, center.y, -2.6);
    scene.add(backGrid);

    const disposableTextures: THREE.Texture[] = [];
    const disposableGeoms: THREE.BufferGeometry[] = [];
    const disposableMats: THREE.Material[] = [];

    // =========================================================================
    // 1. LEFT-SIDE "3:1 重复 × 23 组" BRACKET + LAYER FRAMES + VISION FRAME
    // =========================================================================
    const frameMinX = scaleByParams ? -2.45 : -1.7;
    const frameMaxX = scaleByParams ? 3.45 : 2.78;

    // Outer 3:1 repeat bracket cleanly on the LEFT (-X), outside wide LatentMoE node pills
    {
      const bx = scaleByParams ? -6.9 : -5.85;
      const hook = 0.42;
      const bracketGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(bx + hook, KIMI_K3_OUTER_BRACKET.maxY, 0),
        new THREE.Vector3(bx, KIMI_K3_OUTER_BRACKET.maxY, 0),
        new THREE.Vector3(bx, KIMI_K3_OUTER_BRACKET.minY, 0),
        new THREE.Vector3(bx + hook, KIMI_K3_OUTER_BRACKET.minY, 0),
      ]);
      const bracketMat = new THREE.LineBasicMaterial({ color: 0x3b9673 });
      disposableGeoms.push(bracketGeom);
      disposableMats.push(bracketMat);
      scene.add(new THREE.Line(bracketGeom, bracketMat));

      const { sprite, tex, mat } = createPillSprite(
        KIMI_K3_OUTER_BRACKET.title,
        KIMI_K3_OUTER_BRACKET.sub,
        '#38B28E',
        0.74,
        true
      );
      disposableTextures.push(tex);
      disposableMats.push(mat);
      sprite.position.set(
        bx - 0.35 - sprite.scale.x / 2,
        (KIMI_K3_OUTER_BRACKET.maxY + KIMI_K3_OUTER_BRACKET.minY) / 2,
        0
      );
      scene.add(sprite);
    }

    // Subtle Vision Tower enclosure on upper-left
    {
      const vMinX = -5.45;
      const vMaxX = -2.85;
      const vTopY = 0.65;
      const vBotY = -1.92;
      const vGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(vMinX, vTopY, -0.5),
        new THREE.Vector3(vMaxX, vTopY, -0.5),
        new THREE.Vector3(vMaxX, vBotY, -0.5),
        new THREE.Vector3(vMinX, vBotY, -0.5),
        new THREE.Vector3(vMinX, vTopY, -0.5),
      ]);
      const vMat = new THREE.LineDashedMaterial({
        color: 0x60a5fa,
        dashSize: 0.16,
        gapSize: 0.12,
      });
      disposableGeoms.push(vGeom);
      disposableMats.push(vMat);
      const vLine = new THREE.Line(vGeom, vMat);
      vLine.computeLineDistances();
      scene.add(vLine);

      const { sprite, tex, mat } = createPillSprite(
        '原生多模态视觉塔',
        '27L · 14×14 Patch',
        '#60A5FA',
        0.54,
        false
      );
      disposableTextures.push(tex);
      disposableMats.push(mat);
      sprite.position.set((vMinX + vMaxX) / 2, vTopY + 0.38, -0.5);
      scene.add(sprite);
    }

    // Per-Layer CAD Blueprint Enclosures: solid 90° corner L-brackets + ISO long-dash-dot (—— · —— · ——)
    // Visually unmistakable as a structural boundary, completely distinct from solid violet AttnRes
    // and short-dash KV conduits!
    const appendDashDotSpan = (
      out: number[],
      x1: number,
      y1: number,
      x2: number,
      y2: number,
      z: number
    ) => {
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy);
      if (len < 0.01) return;
      const ux = dx / len;
      const uy = dy / len;

      // Solid anchored corner arms on both ends
      const cornerArm = Math.min(0.36, len * 0.22);
      out.push(x1, y1, z, x1 + ux * cornerArm, y1 + uy * cornerArm, z);
      out.push(x2 - ux * cornerArm, y2 - uy * cornerArm, z, x2, y2, z);

      // Repeating long-dash-dot pattern (—— · —— · ——) across the interior span
      const start = cornerArm + 0.14;
      const end = len - cornerArm - 0.14;
      if (end <= start) return;

      const pattern: [number, boolean][] = [
        [0.07, true],  // crisp dot
        [0.14, false], // gap
        [0.58, true],  // long dash
        [0.14, false], // gap
      ];
      let cursor = start;
      let pIdx = 0;
      while (cursor < end) {
        const [segLen, draw] = pattern[pIdx % pattern.length];
        const next = Math.min(cursor + segLen, end);
        if (draw && next - cursor > 0.02) {
          out.push(
            x1 + ux * cursor,
            y1 + uy * cursor,
            z,
            x1 + ux * next,
            y1 + uy * next,
            z
          );
        }
        cursor = next;
        pIdx++;
      }
    };

    KIMI_K3_CHAIN_GROUPS.forEach((g) => {
      const col = new THREE.Color(g.color);
      const z = -0.68;
      const segs: number[] = [];
      appendDashDotSpan(segs, frameMinX, g.maxY, frameMaxX, g.maxY, z); // top
      appendDashDotSpan(segs, frameMaxX, g.maxY, frameMaxX, g.minY, z); // right
      appendDashDotSpan(segs, frameMaxX, g.minY, frameMinX, g.minY, z); // bottom
      appendDashDotSpan(segs, frameMinX, g.minY, frameMinX, g.maxY, z); // left

      const frameGeom = new THREE.BufferGeometry();
      frameGeom.setAttribute('position', new THREE.Float32BufferAttribute(segs, 3));
      const frameMat = new THREE.LineBasicMaterial({
        color: col.clone().multiplyScalar(0.88),
        transparent: true,
        opacity: 0.72,
      });
      disposableGeoms.push(frameGeom);
      disposableMats.push(frameMat);
      scene.add(new THREE.LineSegments(frameGeom, frameMat));

      const { sprite, tex, mat } = createPillSprite(
        g.title,
        scaleByParams ? g.paramBadge : undefined,
        g.color,
        0.52,
        false
      );
      disposableTextures.push(tex);
      disposableMats.push(mat);
      sprite.position.set((frameMinX + frameMaxX) / 2, g.maxY + 0.04, z);
      scene.add(sprite);
    });

    // =========================================================================
    // 2. OPAQUE LAMBERT BLOCKS + EXACT 1:1 896 ROUTED CUBES + 2 GREEN SHARED CUBES
    // =========================================================================
    const nodeMap = new Map<string, KimiNodeInfo>();
    nodes.forEach((n) => nodeMap.set(n.id, n));

    interface NodeVis {
      info: KimiNodeInfo;
      fillMat: THREE.MeshLambertMaterial;
      haloMat: THREE.LineBasicMaterial;
      sprite?: THREE.Sprite;
      baseSpriteScale?: THREE.Vector3;
    }
    const nodeVisMap = new Map<string, NodeVis>();
    const pickables: THREE.Object3D[] = [];

    // Shared geometries for AttnRes diamonds & 2 green shared experts
    const attnResGeom = new THREE.OctahedronGeometry(0.24, 0);
    const attnResHaloGeom = new THREE.EdgesGeometry(new THREE.OctahedronGeometry(0.32, 0));
    const sharedBoxGeom = new THREE.BoxGeometry(1, 1, 1);
    const sharedBoxEdges = new THREE.EdgesGeometry(sharedBoxGeom);
    const sharedGreenMat = new THREE.MeshLambertMaterial({
      color: 0x34d399,
      emissive: 0x22c55e,
      emissiveIntensity: 0.35,
    });
    const sharedEdgeMat = new THREE.LineBasicMaterial({ color: 0x86efac });
    disposableGeoms.push(attnResGeom, attnResHaloGeom, sharedBoxGeom, sharedBoxEdges);
    disposableMats.push(sharedGreenMat, sharedEdgeMat);

    // Exact 1:1 896 routed expert cubes per LatentMoE layer (16 cols × 4 rows × 14 depth = 896!)
    const ROUTED_COLS = 16;
    const ROUTED_ROWS = 4;
    const ROUTED_DEPTH = 14;
    const ROUTED_PER_LAYER = ROUTED_COLS * ROUTED_ROWS * ROUTED_DEPTH; // 896
    const ACTIVE_TOP_K = 16;
    const routedInstances: { pos: THREE.Vector3; cubeEdge: number }[] = [];
    let moeLayerCounter = 0;

    nodes.forEach((n) => {
      const grp = new THREE.Group();
      grp.position.set(...n.pos);
      scene.add(grp);

      const baseCol = new THREE.Color(n.color);
      const isAttnRes = n.kind === 'attnres';
      const isIO = n.kind === 'io';
      const isMoe = n.kind === 'moe';

      let fillGeom: THREE.BufferGeometry;
      if (isAttnRes) {
        fillGeom = attnResGeom;
      } else {
        fillGeom = new THREE.BoxGeometry(n.size[0], n.size[1], n.size[2]);
        disposableGeoms.push(fillGeom);
      }

      const fillMat = new THREE.MeshLambertMaterial({
        color: isMoe
          ? baseCol.clone().multiplyScalar(0.32)
          : isIO
          ? baseCol.clone().multiplyScalar(0.5)
          : baseCol.clone().multiplyScalar(0.84),
        emissive: baseCol,
        emissiveIntensity: isAttnRes ? 0.42 : isMoe ? 0.08 : 0.14,
        transparent: isIO || isMoe,
        opacity: isIO ? 0.25 : isMoe ? 0.12 : 1.0,
        depthWrite: !(isIO || isMoe),
      });
      disposableMats.push(fillMat);

      const mesh = new THREE.Mesh(fillGeom, fillMat);
      mesh.userData = { nodeId: n.id };
      grp.add(mesh);
      pickables.push(mesh);

      if (!isAttnRes) {
        const edgeGeom = new THREE.EdgesGeometry(fillGeom);
        const edgeMat = new THREE.LineBasicMaterial({
          color: baseCol.clone().lerp(new THREE.Color(0xffffff), isMoe ? 0.15 : 0.28),
        });
        disposableGeoms.push(edgeGeom);
        disposableMats.push(edgeMat);
        grp.add(new THREE.LineSegments(edgeGeom, edgeMat));
      }

      const haloGeom = isAttnRes
        ? attnResHaloGeom
        : new THREE.EdgesGeometry(
            new THREE.BoxGeometry(n.size[0] + 0.12, n.size[1] + 0.12, n.size[2] + 0.12)
          );
      if (!isAttnRes) disposableGeoms.push(haloGeom);
      const haloMat = new THREE.LineBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
      });
      disposableMats.push(haloMat);
      grp.add(new THREE.LineSegments(haloGeom, haloMat));

      // Inside Stable LatentMoE: 896 stacked routed cubes (left) + 2 green shared cubes (right)!
      if (isMoe) {
        moeLayerCounter++;
        const padX = 0.09;
        const padY = 0.09;
        const padZ = 0.08;
        const innerW = n.size[0] - padX * 2;
        const innerH = n.size[1] - padY * 2;
        const innerD = n.size[2] - padZ * 2;

        // Compact right column for 2 stacked BF16 Shared Experts (bright green)
        const sharedColW = Math.min(0.28, innerW * 0.125);
        const sharedGap = 0.07;
        const routedW = innerW - sharedColW - sharedGap;
        const routedStartX = -innerW / 2;

        const pitchX = routedW / ROUTED_COLS;
        const pitchY = innerH / ROUTED_ROWS;
        const pitchZ = innerD / ROUTED_DEPTH;
        const cubeEdge = Math.min(pitchX, pitchY, pitchZ) * 0.78;

        const gridSpanX = pitchX * (ROUTED_COLS - 1);
        const gridSpanY = pitchY * (ROUTED_ROWS - 1);
        const gridSpanZ = pitchZ * (ROUTED_DEPTH - 1);
        const gridCenterX = routedStartX + routedW / 2;

        for (let r = 0; r < ROUTED_ROWS; r++) {
          const ly = -gridSpanY / 2 + r * pitchY;
          for (let c = 0; c < ROUTED_COLS; c++) {
            const lx = gridCenterX - gridSpanX / 2 + c * pitchX;
            for (let d = 0; d < ROUTED_DEPTH; d++) {
              const lz = -gridSpanZ / 2 + d * pitchZ;
              routedInstances.push({
                pos: new THREE.Vector3(n.pos[0] + lx, n.pos[1] + ly, n.pos[2] + lz),
                cubeEdge,
              });
            }
          }
        }

        // 2 stacked compact bright green Shared Expert cubes on the right
        const sharedCubeEdge = Math.min(sharedColW * 0.92, innerH * 0.41);
        const sharedX = innerW / 2 - sharedColW / 2;
        const sharedOffsetsY = [sharedCubeEdge * 0.62, -sharedCubeEdge * 0.62];
        sharedOffsetsY.forEach((sy) => {
          const sCube = new THREE.Mesh(sharedBoxGeom, sharedGreenMat);
          sCube.scale.set(sharedCubeEdge, sharedCubeEdge, sharedCubeEdge);
          sCube.position.set(sharedX, sy, 0);
          const sEdges = new THREE.LineSegments(sharedBoxEdges, sharedEdgeMat);
          sCube.add(sEdges);
          grp.add(sCube);
        });
      }

      let sprite: THREE.Sprite | undefined;
      let baseSpriteScale: THREE.Vector3 | undefined;

      if (n.label) {
        const sub = scaleByParams ? n.paramSubLabel : undefined;
        const { sprite: sp, tex, mat } = createPillSprite(n.label, sub, n.color, 0.56, false);
        disposableTextures.push(tex);
        disposableMats.push(mat);
        const isVision = n.kind === 'vision';
        const isRightLabel = n.kind === 'attnres';
        if (isVision) {
          sp.position.set(-n.size[0] / 2 - 0.32 - sp.scale.x / 2, 0, 0);
        } else if (isRightLabel) {
          sp.position.set(-n.size[0] / 2 - 0.45 - sp.scale.x / 2, 0, 0);
        } else {
          sp.position.set(-n.size[0] / 2 - 0.34 - sp.scale.x / 2, 0, 0);
        }
        grp.add(sp);
        sprite = sp;
        baseSpriteScale = sp.scale.clone();
      }

      nodeVisMap.set(n.id, { info: n, fillMat, haloMat, sprite, baseSpriteScale });
    });

    // InstancedMesh for ALL 4 × 896 = 3,584 routed cubes with crisp framed edges (1 draw call!)
    const idleExpertTex = createCubeEdgeTexture('#3A2319', '#A86E4B', 8);
    const activeExpertTex = createCubeEdgeTexture('#FFBC70', '#FFF7E8', 9);
    disposableTextures.push(idleExpertTex, activeExpertTex);

    const expertCubeGeom = new THREE.BoxGeometry(1, 1, 1);
    const expertCubeMat = new THREE.MeshLambertMaterial({
      map: idleExpertTex,
      color: 0xffffff,
      emissive: 0x24140e,
      emissiveIntensity: 0.35,
    });
    disposableGeoms.push(expertCubeGeom);
    disposableMats.push(expertCubeMat);

    const routedMesh = new THREE.InstancedMesh(
      expertCubeGeom,
      expertCubeMat,
      routedInstances.length
    );
    const instMat4 = new THREE.Matrix4();
    const instQuat = new THREE.Quaternion();
    const instScaleVec = new THREE.Vector3();
    routedInstances.forEach((inst, i) => {
      instScaleVec.set(inst.cubeEdge, inst.cubeEdge, inst.cubeEdge);
      instMat4.compose(inst.pos, instQuat, instScaleVec);
      routedMesh.setMatrixAt(i, instMat4);
    });
    routedMesh.instanceMatrix.needsUpdate = true;
    scene.add(routedMesh);

    // InstancedMesh for Top-16 glowing orange active cubes per layer (1 draw call!)
    const activeCubeMat = new THREE.MeshBasicMaterial({ map: activeExpertTex });
    disposableMats.push(activeCubeMat);
    const activeExpertMesh = new THREE.InstancedMesh(
      expertCubeGeom,
      activeCubeMat,
      moeLayerCounter * ACTIVE_TOP_K
    );

    // Deterministic Top-16 patterns biased toward front Z planes so glowing cubes shine clearly
    const sparseActivePatterns: number[][] = [];
    for (let p = 0; p < 6; p++) {
      const picks: number[] = [];
      for (let k = 0; k < ACTIVE_TOP_K; k++) {
        const r = (k * 3 + p) % ROUTED_ROWS;
        const c = (k * 5 + p * 3 + r * 2) % ROUTED_COLS;
        const d =
          k < 12
            ? ROUTED_DEPTH - 1 - ((k + p) % 3) // front 3 visible layers!
            : (k * 3 + p) % ROUTED_DEPTH;
        picks.push(r * ROUTED_COLS * ROUTED_DEPTH + c * ROUTED_DEPTH + d);
      }
      sparseActivePatterns.push(picks);
    }

    const applySparseExpertActive = (tick: number) => {
      let writeIdx = 0;
      for (let layer = 0; layer < moeLayerCounter; layer++) {
        const pat = sparseActivePatterns[(tick + layer) % sparseActivePatterns.length];
        const layerBase = layer * ROUTED_PER_LAYER;
        for (let k = 0; k < pat.length; k++) {
          const inst = routedInstances[layerBase + pat[k]];
          if (!inst) continue;
          const popEdge = inst.cubeEdge * 1.48;
          instScaleVec.set(popEdge, popEdge, popEdge);
          instMat4.compose(inst.pos, instQuat, instScaleVec);
          activeExpertMesh.setMatrixAt(writeIdx++, instMat4);
        }
      }
      activeExpertMesh.instanceMatrix.needsUpdate = true;
    };
    applySparseExpertActive(0);
    scene.add(activeExpertMesh);

    // =========================================================================
    // 2.2 BLOCK ATTNRES DEPTH-ATTENTION BUS (INNER RIGHT X = 2.08)
    // Visualizes Kimi K3's signature Block AttnRes (snapshot every 12 layers ->
    // dynamic learned softmax retrieval into every AttnRes node across depth!)
    // =========================================================================
    const busX = scaleByParams ? 2.8 : 2.08;
    const attnResNodes = nodes.filter((n) => n.kind === 'attnres');
    const attnResBusSegs: number[] = [];
    const busParticleTracks: Float32Array[] = [];
    const LUT_STEPS = 24;

    if (attnResNodes.length >= 2) {
      const topY = attnResNodes[0].pos[1];
      const botY = attnResNodes[attnResNodes.length - 1].pos[1];

      // Main vertical depth-memory bus line (block_residual)
      attnResBusSegs.push(busX, topY, 0, busX, botY, 0);

      // Snapshot tap from L0 AttnRes into the bus + retrieval taps into every AttnRes node
      attnResNodes.forEach((ar, idx) => {
        const arRightX = ar.pos[0] + ar.size[0] / 2;
        attnResBusSegs.push(busX, ar.pos[1], 0, arRightX, ar.pos[1], 0);
        // Bake flowing violet retrieval particle from bus -> AttnRes node (every 2nd node for clean motion)
        if (idx > 0) {
          const curve = new THREE.LineCurve3(
            new THREE.Vector3(busX, ar.pos[1], 0),
            new THREE.Vector3(arRightX, ar.pos[1], 0)
          );
          const pts = curve.getPoints(LUT_STEPS);
          const arr = new Float32Array((LUT_STEPS + 1) * 3);
          for (let s = 0; s <= LUT_STEPS; s++) {
            arr[s * 3] = pts[s].x;
            arr[s * 3 + 1] = pts[s].y;
            arr[s * 3 + 2] = pts[s].z;
          }
          busParticleTracks.push(arr);
        }
      });

      // Vertical flowing stream along the Block Residual bus itself
      const vertCurve = new THREE.LineCurve3(
        new THREE.Vector3(busX, topY, 0),
        new THREE.Vector3(busX, botY, 0)
      );
      const vPts = vertCurve.getPoints(LUT_STEPS);
      const vArr = new Float32Array((LUT_STEPS + 1) * 3);
      for (let s = 0; s <= LUT_STEPS; s++) {
        vArr[s * 3] = vPts[s].x;
        vArr[s * 3 + 1] = vPts[s].y;
        vArr[s * 3 + 2] = vPts[s].z;
      }
      busParticleTracks.push(vArr);

      const busGeom = new THREE.BufferGeometry();
      busGeom.setAttribute('position', new THREE.Float32BufferAttribute(attnResBusSegs, 3));
      const busMat = new THREE.LineBasicMaterial({ color: 0xa855f7 });
      disposableGeoms.push(busGeom);
      disposableMats.push(busMat);
      scene.add(new THREE.LineSegments(busGeom, busMat));

      // Crisp label for Block AttnRes Bus cleanly above Layer 0 on the right
      const { sprite, tex, mat } = createPillSprite(
        'Block AttnRes',
        '每12层快照 · 跨块检索',
        '#C084FC',
        0.54,
        false
      );
      disposableTextures.push(tex);
      disposableMats.push(mat);
      sprite.position.set(busX + 0.25 + sprite.scale.x / 2, topY + 0.95, 0);
      scene.add(sprite);
    }

    // =========================================================================
    // 2.5 RIGHT-SIDE KV CACHE & O(1) STATE SIMULATOR
    // - KDA Layers (L0–L3): Fixed O(1) State S_t (3.0 MB/layer BF16) + sync scan balls + sharp flash
    // - Gated MLA Layer (L4): Growing O(N) Latent KV Cache (576d = 512 + 64, 42× compressed!)
    // =========================================================================
    const KV_MAX_BLOCKS = 16;
    const KV_BLOCK_PITCH = 0.34;
    const kvStartX = frameMaxX + 1.0;
    let kvBlocksMesh: THREE.InstancedMesh | null = null;
    let kvScanBall: THREE.Mesh | null = null;
    let mlaY = 0;
    let mlaRightEdgeX = 1.1;
    const kdaStateMats: THREE.MeshLambertMaterial[] = [];
    const kdaStateMeshes: THREE.Mesh[] = [];
    const kdaScanTracks: { ball: THREE.Mesh; startX: number; endX: number; y: number }[] = [];

    if (showKvSim) {
      const kdaMixers = nodes.filter((n) => n.kind === 'kda');
      const mlaMixer = nodes.find((n) => n.kind === 'mla');

      const stateCubeGeom = new THREE.BoxGeometry(0.56, 0.44, 0.56);
      const stateEdgeGeom = new THREE.EdgesGeometry(stateCubeGeom);
      const stateEdgeMat = new THREE.LineBasicMaterial({ color: 0x6ee7b7 });
      const kdaBallGeom = new THREE.SphereGeometry(0.095, 8, 8);
      const kdaBallMat = new THREE.MeshBasicMaterial({
        color: 0xc6ffea,
        depthTest: false,
      });
      disposableGeoms.push(stateCubeGeom, stateEdgeGeom, kdaBallGeom);
      disposableMats.push(stateEdgeMat, kdaBallMat);

      kdaMixers.forEach((m, idx) => {
        const sMat = new THREE.MeshLambertMaterial({
          color: 0x1d684f,
          emissive: 0x34d399,
          emissiveIntensity: 0.2,
        });
        disposableMats.push(sMat);
        kdaStateMats.push(sMat);

        const cubeCenterX = kvStartX + 0.32;
        const cube = new THREE.Mesh(stateCubeGeom, sMat);
        cube.position.set(cubeCenterX, m.pos[1], 0);
        cube.add(new THREE.LineSegments(stateEdgeGeom, stateEdgeMat));
        scene.add(cube);
        kdaStateMeshes.push(cube);

        const kdaRightX = m.pos[0] + m.size[0] / 2;
        const cGeom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(kdaRightX, m.pos[1], 0),
          new THREE.Vector3(cubeCenterX, m.pos[1], 0),
        ]);
        const cMat = new THREE.LineDashedMaterial({
          color: 0x38b28e,
          dashSize: 0.14,
          gapSize: 0.1,
        });
        disposableGeoms.push(cGeom);
        disposableMats.push(cMat);
        const cLine = new THREE.Line(cGeom, cMat);
        cLine.computeLineDistances();
        scene.add(cLine);

        const sBall = new THREE.Mesh(kdaBallGeom, kdaBallMat);
        sBall.position.set(cubeCenterX, m.pos[1], 0);
        sBall.renderOrder = 15;
        scene.add(sBall);
        kdaScanTracks.push({
          ball: sBall,
          startX: kdaRightX,
          endX: cubeCenterX,
          y: m.pos[1],
        });

        // Clean single top label on L0 KDA State cube
        if (idx === 0) {
          const { sprite, tex, mat } = createPillSprite(
            'State Sₜ',
            'O(1) 恒定 3MB/层',
            '#38B28E',
            0.62,
            false
          );
          disposableTextures.push(tex);
          disposableMats.push(mat);
          sprite.position.set(kvStartX + 0.92 + sprite.scale.x / 2, m.pos[1], 0);
          scene.add(sprite);
        }
      });

      // Layer 4 (Gated MLA): Growing O(N) Compressed Latent KV Cache (512 + 64 = 576d)
      if (mlaMixer) {
        mlaY = mlaMixer.pos[1];
        mlaRightEdgeX = mlaMixer.pos[0] + mlaMixer.size[0] / 2;

        const trackEnd = kvStartX + KV_MAX_BLOCKS * KV_BLOCK_PITCH;
        const railGeom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(mlaRightEdgeX, mlaY, 0),
          new THREE.Vector3(trackEnd, mlaY, 0),
        ]);
        const railMat = new THREE.LineDashedMaterial({
          color: 0x5b93e6,
          dashSize: 0.14,
          gapSize: 0.1,
        });
        disposableGeoms.push(railGeom);
        disposableMats.push(railMat);
        const railLine = new THREE.Line(railGeom, railMat);
        railLine.computeLineDistances();
        scene.add(railLine);

        const kvBlockGeom = new THREE.BoxGeometry(0.25, 0.44, 0.56);
        const kvBlockMat = new THREE.MeshLambertMaterial({
          color: 0x6ea8eb,
          emissive: 0x3b82f6,
          emissiveIntensity: 0.25,
        });
        disposableGeoms.push(kvBlockGeom);
        disposableMats.push(kvBlockMat);
        kvBlocksMesh = new THREE.InstancedMesh(kvBlockGeom, kvBlockMat, KV_MAX_BLOCKS);
        scene.add(kvBlocksMesh);

        const scanGeom = new THREE.SphereGeometry(0.11, 14, 12);
        const scanMat = new THREE.MeshBasicMaterial({
          color: 0xd8f3ff,
          depthTest: false,
        });
        disposableGeoms.push(scanGeom);
        disposableMats.push(scanMat);
        kvScanBall = new THREE.Mesh(scanGeom, scanMat);
        kvScanBall.position.set(kvStartX, mlaY, 0);
        kvScanBall.renderOrder = 15;
        scene.add(kvScanBall);

        const { sprite, tex, mat } = createPillSprite(
          'Latent KV (576d)',
          'O(N) 压缩 42×',
          '#5B93E6',
          0.64,
          true
        );
        disposableTextures.push(tex);
        disposableMats.push(mat);
        sprite.position.set(kvStartX + 1.85, mlaY + 0.72, 0);
        scene.add(sprite);
      }
    }

    // =========================================================================
    // 3. BATCHED LINES + PRE-BAKED O(1) PARTICLE LUT
    // =========================================================================
    interface ParticleLUT {
      coords: Float32Array;
      phase: number;
      speed: number;
      scale: number;
      color: THREE.Color;
    }

    const particles: ParticleLUT[] = [];
    const arrowTransforms: { pos: THREE.Vector3; quat: THREE.Quaternion; color: THREE.Color }[] = [];
    const mainSegPositions: number[] = [];
    const prefixSegPositions: number[] = [];
    const visionSegPositions: number[] = [];
    const upVec = new THREE.Vector3(0, 1, 0);

    // Add violet Block AttnRes bus particles
    busParticleTracks.forEach((coords, i) => {
      const isMainBus = i === busParticleTracks.length - 1;
      particles.push({
        coords,
        phase: (i * 0.17) % 1,
        speed: isMainBus ? 0.16 : 0.45,
        scale: isMainBus ? 1.05 : 0.78,
        color: new THREE.Color(0xd8b4fe),
      });
      if (isMainBus) {
        particles.push({
          coords,
          phase: 0.5,
          speed: 0.16,
          scale: 1.05,
          color: new THREE.Color(0xd8b4fe),
        });
      }
    });

    KIMI_K3_CHAIN_EDGES.forEach((edge: KimiEdgeInfo, idx: number) => {
      const src = nodeMap.get(edge.from);
      const tgt = nodeMap.get(edge.to);
      if (!src || !tgt) return;

      const pA = new THREE.Vector3(...src.pos);
      const pB = new THREE.Vector3(...tgt.pos);
      let curve: THREE.Curve<THREE.Vector3>;

      if (edge.kind === 'prefix') {
        const start = new THREE.Vector3(pA.x + src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x + tgt.size[0] / 2, pB.y, pB.z);
        const outX = edge.arcOutX ?? 1.55;
        curve = new THREE.CubicBezierCurve3(
          start,
          new THREE.Vector3(outX, start.y, start.z),
          new THREE.Vector3(outX, end.y, end.z),
          end
        );
      } else if (edge.kind === 'vision' && Math.abs(pA.x - pB.x) > 0.5) {
        const start = new THREE.Vector3(pA.x + src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x - tgt.size[0] / 2, pB.y, pB.z);
        curve = new THREE.LineCurve3(start, end);
      } else {
        const start = new THREE.Vector3(pA.x, pA.y - src.size[1] / 2, pA.z);
        const end = new THREE.Vector3(pB.x, pB.y + tgt.size[1] / 2, pB.z);
        curve = new THREE.LineCurve3(start, end);
      }

      const hex =
        edge.kind === 'prefix'
          ? 0x9b7bc7
          : edge.kind === 'vision'
          ? 0x818cf8
          : 0x5bb3d1;

      const sampled = curve.getPoints(LUT_STEPS);
      const coords = new Float32Array((LUT_STEPS + 1) * 3);
      for (let s = 0; s <= LUT_STEPS; s++) {
        coords[s * 3] = sampled[s].x;
        coords[s * 3 + 1] = sampled[s].y;
        coords[s * 3 + 2] = sampled[s].z;
      }

      const bucket =
        edge.kind === 'prefix'
          ? prefixSegPositions
          : edge.kind === 'vision'
          ? visionSegPositions
          : mainSegPositions;
      const stepStride = edge.kind === 'prefix' ? 1 : LUT_STEPS;
      for (let s = 0; s < LUT_STEPS; s += stepStride) {
        const next = Math.min(s + stepStride, LUT_STEPS);
        bucket.push(
          sampled[s].x,
          sampled[s].y,
          sampled[s].z,
          sampled[next].x,
          sampled[next].y,
          sampled[next].z
        );
      }

      const endPt = sampled[LUT_STEPS];
      const prevPt = sampled[LUT_STEPS - 1];
      const tangent = endPt.clone().sub(prevPt).normalize();
      arrowTransforms.push({
        pos: endPt.clone().addScaledVector(tangent, -0.09),
        quat: new THREE.Quaternion().setFromUnitVectors(upVec, tangent),
        color: new THREE.Color(hex),
      });

      const isMain = edge.kind === 'data' || edge.kind === 'vision';
      const pColor = new THREE.Color(
        edge.kind === 'vision'
          ? 0xa5b4fc
          : edge.kind === 'prefix'
          ? 0xc4b5fd
          : 0xbef2ff
      );
      const pScale = isMain ? 1.32 : 0.8;
      const pSpeed = isMain ? 0.56 : 0.34;
      particles.push({
        coords,
        phase: (idx * 0.21) % 1,
        speed: pSpeed,
        scale: pScale,
        color: pColor,
      });
    });

    if (mainSegPositions.length > 0) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(mainSegPositions, 3));
      const m = new THREE.LineBasicMaterial({ color: 0x5bb3d1 });
      disposableGeoms.push(g);
      disposableMats.push(m);
      scene.add(new THREE.LineSegments(g, m));
    }
    if (prefixSegPositions.length > 0) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(prefixSegPositions, 3));
      const m = new THREE.LineBasicMaterial({ color: 0x6f5794 });
      disposableGeoms.push(g);
      disposableMats.push(m);
      scene.add(new THREE.LineSegments(g, m));
    }
    if (visionSegPositions.length > 0) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(visionSegPositions, 3));
      const m = new THREE.LineBasicMaterial({ color: 0x818cf8 });
      disposableGeoms.push(g);
      disposableMats.push(m);
      scene.add(new THREE.LineSegments(g, m));
    }

    const coneGeom = new THREE.ConeGeometry(0.075, 0.2, 6);
    const coneMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    disposableGeoms.push(coneGeom);
    disposableMats.push(coneMat);
    const arrowMesh = new THREE.InstancedMesh(coneGeom, coneMat, arrowTransforms.length);
    const tmpMat = new THREE.Matrix4();
    const oneScale = new THREE.Vector3(1, 1, 1);
    arrowTransforms.forEach((a, i) => {
      tmpMat.compose(a.pos, a.quat, oneScale);
      arrowMesh.setMatrixAt(i, tmpMat);
      arrowMesh.setColorAt(i, a.color);
    });
    arrowMesh.instanceMatrix.needsUpdate = true;
    if (arrowMesh.instanceColor) arrowMesh.instanceColor.needsUpdate = true;
    scene.add(arrowMesh);

    const dotGeom = new THREE.SphereGeometry(0.068, 6, 6);
    const dotMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    disposableGeoms.push(dotGeom);
    disposableMats.push(dotMat);
    const particleMesh = new THREE.InstancedMesh(dotGeom, dotMat, particles.length);
    particles.forEach((p, i) => particleMesh.setColorAt(i, p.color));
    if (particleMesh.instanceColor) particleMesh.instanceColor.needsUpdate = true;
    scene.add(particleMesh);

    // =========================================================================
    // 4. INTERSECTION OBSERVER + STRICT SINGLE-RAF LOOP (ZERO FORK BOMB)
    // =========================================================================
    let isVisibleInViewport = true;
    let animId = 0;
    let loopRunning = false;
    let hoveredNodeId: string | null = null;

    const io = new IntersectionObserver(
      (entries) => {
        const vis = entries[0]?.isIntersecting ?? true;
        isVisibleInViewport = vis;
        if (vis) startLoop();
      },
      { threshold: 0.02 }
    );
    io.observe(container);

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPt = { x: 0, y: 0 };
    let downButton = -1;
    let isUserInteracting = false;

    const getHit = (cx: number, cy: number): string | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((cx - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((cy - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      return hits.length > 0 ? (hits[0].object.userData.nodeId as string) : null;
    };

    const onControlsStart = () => {
      isUserInteracting = true;
    };
    const onControlsEnd = () => {
      isUserInteracting = false;
    };
    controls.addEventListener('start', onControlsStart);
    controls.addEventListener('end', onControlsEnd);

    // Prevent browser middle-click auto-scroll icon so middle-drag pans cleanly
    const onMouseDownPreventMiddle = (e: MouseEvent) => {
      if (e.button === 1) e.preventDefault();
    };
    const onAuxClick = (e: MouseEvent) => {
      if (e.button === 1) e.preventDefault();
    };

    const onDown = (e: PointerEvent) => {
      downPt = { x: e.clientX, y: e.clientY };
      downButton = e.button;
      if (e.button === 1) e.preventDefault();
    };
    const onUp = (e: PointerEvent) => {
      if (downButton === 0 && e.button === 0 && Math.hypot(e.clientX - downPt.x, e.clientY - downPt.y) < 6) {
        const hit = getHit(e.clientX, e.clientY);
        stateRef.current.onSelect(hit);
      }
      downButton = -1;
    };
    let lastHoverCheck = 0;
    const onMove = (e: PointerEvent) => {
      if (isUserInteracting) return;
      const now = performance.now();
      if (now - lastHoverCheck < 55) return;
      lastHoverCheck = now;
      const hit = getHit(e.clientX, e.clientY);
      hoveredNodeId = hit;
      renderer.domElement.style.cursor = hit ? 'pointer' : 'grab';
    };

    renderer.domElement.addEventListener('mousedown', onMouseDownPreventMiddle);
    renderer.domElement.addEventListener('auxclick', onAuxClick);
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
    // 5. ZERO-ALLOCATION O(1) RENDER LOOP
    // =========================================================================
    let playT = 0;
    let lastFrameTime = performance.now();
    let lastReset = resetRef.current;
    let resetting = false;
    let lastExpertTick = 0;
    let lastReportedKvBlocks = -1;
    let prevKvPreset = stateRef.current.kvPreset;
    let autoKvBlocks = 1;
    let kvScanDir: -1 | 1 = -1;
    let kvScanX = kvStartX + 0.16;
    let kvBallCurScale = 0.45;
    const KV_READ_SPEED = 7.5;
    const KV_WRITE_SPEED = 10.5;
    const kvMat4 = new THREE.Matrix4();
    const kvPosVec = new THREE.Vector3();
    const kvScaleVec = new THREE.Vector3();
    const kvZeroScale = new THREE.Vector3(0, 0, 0);
    const kdaBaseColor = new THREE.Color(0x1d684f);
    const kdaFlashColor = new THREE.Color(0x86efac);

    const pPos = new THREE.Vector3();
    const pScaleVec = new THREE.Vector3();
    const idQuat = new THREE.Quaternion();
    const pMat4 = new THREE.Matrix4();

    const step = (now: number) => {
      if (!isVisibleInViewport) {
        loopRunning = false;
        animId = 0;
        return;
      }

      const elapsedMs = Math.max(0, now - lastFrameTime);
      const dt = Math.min(elapsedMs / 1000, 0.05);
      lastFrameTime = now;
      playT += dt;

      const expertTick = Math.floor(playT / 1.5);
      if (expertTick !== lastExpertTick) {
        lastExpertTick = expertTick;
        applySparseExpertActive(expertTick);
      }

      const sel = stateRef.current.selectedId;
      const hov = hoveredNodeId;

      if (resetRef.current !== lastReset) {
        lastReset = resetRef.current;
        resetting = true;
      }
      if (resetting) {
        camera.position.lerp(DEFAULT_CAM, 0.16);
        controls.target.lerp(DEFAULT_TARGET, 0.16);
        if (camera.position.distanceTo(DEFAULT_CAM) < 0.08) resetting = false;
      }

      nodeVisMap.forEach((nv, id) => {
        const isSel = id === sel;
        const isHov = id === hov;
        const targetEmissive = isSel
          ? 0.56
          : isHov
          ? 0.36
          : nv.info.kind === 'attnres'
          ? 0.42
          : 0.14;
        if (Math.abs(nv.fillMat.emissiveIntensity - targetEmissive) > 0.01) {
          nv.fillMat.emissiveIntensity = THREE.MathUtils.lerp(
            nv.fillMat.emissiveIntensity,
            targetEmissive,
            0.25
          );
        }
        const targetHalo = isSel ? 0.92 : 0;
        if (Math.abs(nv.haloMat.opacity - targetHalo) > 0.01) {
          nv.haloMat.opacity = THREE.MathUtils.lerp(nv.haloMat.opacity, targetHalo, 0.25);
        }
        if (nv.sprite && nv.baseSpriteScale) {
          const mul = isSel ? 1.12 : isHov ? 1.06 : 1.0;
          const tx = nv.baseSpriteScale.x * mul;
          if (Math.abs(nv.sprite.scale.x - tx) > 0.01) {
            nv.sprite.scale.set(
              THREE.MathUtils.lerp(nv.sprite.scale.x, tx, 0.25),
              THREE.MathUtils.lerp(nv.sprite.scale.y, nv.baseSpriteScale.y * mul, 0.25),
              1
            );
          }
        }
      });

      // Right-Side KV Cache & O(1) KDA State Simulator
      if (showKvSim && kvBlocksMesh) {
        const preset = stateRef.current.kvPreset;
        if (preset !== prevKvPreset) {
          prevKvPreset = preset;
          if (preset === 'auto') {
            autoKvBlocks = 1;
            kvScanX = kvStartX + 0.16;
            kvBallCurScale = 0.45;
            kvScanDir = -1;
          }
        }

        let activeBlocks = 1;
        if (preset === '4K') activeBlocks = 1;
        else if (preset === '64K') activeBlocks = 4;
        else if (preset === '256K') activeBlocks = 9;
        else if (preset === '1M') activeBlocks = 16;
        else activeBlocks = autoKvBlocks;

        let syncU = 0;
        if (kvScanBall) {
          const isGrowingAuto = preset === 'auto' && autoKvBlocks < KV_MAX_BLOCKS;
          const rightTargetX = isGrowingAuto
            ? kvStartX + 0.16 + autoKvBlocks * KV_BLOCK_PITCH
            : kvStartX + 0.16 + (activeBlocks - 1) * KV_BLOCK_PITCH;

          if (kvScanX > rightTargetX) kvScanX = rightTargetX;
          if (kvScanX < mlaRightEdgeX) kvScanX = mlaRightEdgeX;

          if (kvScanDir === -1) {
            kvScanX -= KV_READ_SPEED * dt;
            if (kvScanX <= mlaRightEdgeX) {
              if (preset === 'auto' && autoKvBlocks >= KV_MAX_BLOCKS) {
                autoKvBlocks = 1;
                activeBlocks = 1;
                kvScanX = kvStartX + 0.16;
                kvBallCurScale = 0.45;
                kvScanDir = -1;
              } else {
                kvScanX = mlaRightEdgeX;
                kvScanDir = 1;
              }
            }
          } else {
            kvScanX += KV_WRITE_SPEED * dt;
            if (kvScanX >= rightTargetX) {
              kvScanX = rightTargetX;
              if (preset === 'auto' && autoKvBlocks < KV_MAX_BLOCKS) {
                autoKvBlocks += 1;
                activeBlocks = autoKvBlocks;
              }
              kvScanDir = -1;
            }
          }

          const spanX = Math.max(0.001, rightTargetX - mlaRightEdgeX);
          syncU = THREE.MathUtils.clamp((kvScanX - mlaRightEdgeX) / spanX, 0, 1);

          const kvFrac = (activeBlocks - 1) / (KV_MAX_BLOCKS - 1);
          const targetBallScale = 0.45 * Math.pow(7.2, kvFrac);
          kvBallCurScale = THREE.MathUtils.lerp(kvBallCurScale, targetBallScale, 0.16);
          kvScanBall.scale.set(kvBallCurScale, kvBallCurScale, kvBallCurScale);
          kvScanBall.position.set(kvScanX, mlaY, 0);
        }

        // Synchronize all 4 KDA State cubes & scan balls in lockstep with MLA's decode cadence!
        const hitFlash = Math.pow(syncU, 3);
        const kdaPulse = 0.12 + hitFlash * 1.15;
        const kdaCubeScale = 1 + hitFlash * 0.14;
        for (let i = 0; i < kdaStateMats.length; i++) {
          kdaStateMats[i].color.copy(kdaBaseColor).lerp(kdaFlashColor, hitFlash * 0.85);
          kdaStateMats[i].emissiveIntensity = kdaPulse;
          kdaStateMeshes[i].scale.set(kdaCubeScale, kdaCubeScale, kdaCubeScale);
        }
        for (let i = 0; i < kdaScanTracks.length; i++) {
          const tr = kdaScanTracks[i];
          const x = tr.startX + syncU * (tr.endX - tr.startX);
          tr.ball.position.set(x, tr.y, 0);
        }

        if (activeBlocks !== lastReportedKvBlocks) {
          lastReportedKvBlocks = activeBlocks;
          for (let b = 0; b < KV_MAX_BLOCKS; b++) {
            if (b < activeBlocks) {
              kvPosVec.set(kvStartX + 0.16 + b * KV_BLOCK_PITCH, mlaY, 0);
              kvScaleVec.set(1, 1, 1);
              kvMat4.compose(kvPosVec, idQuat, kvScaleVec);
            } else {
              kvPosVec.set(kvStartX, mlaY, 0);
              kvMat4.compose(kvPosVec, idQuat, kvZeroScale);
            }
            kvBlocksMesh.setMatrixAt(b, kvMat4);
          }
          kvBlocksMesh.instanceMatrix.needsUpdate = true;
          if (preset === 'auto') {
            stateRef.current.onAutoKvStep?.(activeBlocks);
          }
        }
      }

      // Pure O(1) Float32Array interpolation for ALL flowing data & AttnRes particles
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const t = (p.phase + playT * p.speed) % 1;
        const fIdx = t * LUT_STEPS;
        const idx0 = fIdx | 0;
        const idx1 = idx0 < LUT_STEPS ? idx0 + 1 : LUT_STEPS;
        const frac = fIdx - idx0;
        const o0 = idx0 * 3;
        const o1 = idx1 * 3;
        const c = p.coords;

        pPos.set(
          c[o0] + (c[o1] - c[o0]) * frac,
          c[o0 + 1] + (c[o1 + 1] - c[o0 + 1]) * frac,
          c[o0 + 2] + (c[o1 + 2] - c[o0 + 2]) * frac
        );
        const env = Math.sin(t * Math.PI);
        const s = p.scale * (0.35 + 0.65 * env);
        pScaleVec.set(s, s, s);
        pMat4.compose(pPos, idQuat, pScaleVec);
        particleMesh.setMatrixAt(i, pMat4);
      }
      particleMesh.instanceMatrix.needsUpdate = true;

      controls.update();
      renderer.render(scene, camera);
      animId = requestAnimationFrame(step);
    };

    const startLoop = () => {
      if (loopRunning || !isVisibleInViewport) return;
      loopRunning = true;
      lastFrameTime = performance.now();
      animId = requestAnimationFrame(step);
    };

    startLoop();

    return () => {
      loopRunning = false;
      io.disconnect();
      if (animId) cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      controls.removeEventListener('start', onControlsStart);
      controls.removeEventListener('end', onControlsEnd);
      renderer.domElement.removeEventListener('mousedown', onMouseDownPreventMiddle);
      renderer.domElement.removeEventListener('auxclick', onAuxClick);
      renderer.domElement.removeEventListener('pointerdown', onDown);
      renderer.domElement.removeEventListener('pointerup', onUp);
      renderer.domElement.removeEventListener('pointermove', onMove);
      controls.dispose();
      disposableTextures.forEach((t) => t.dispose());
      disposableGeoms.forEach((g) => g.dispose());
      disposableMats.forEach((m) => m.dispose());
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [nodes, scaleByParams, showKvSim]);

  if (webglError) {
    return (
      <div className="h-[580px] sm:h-[640px] flex items-center justify-center bg-[#08090D] text-[#9399A2] text-sm font-mono">
        当前浏览器环境暂不支持 WebGL 3D 渲染
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className="relative w-full h-[580px] sm:h-[640px] select-none cursor-grab active:cursor-grabbing overflow-hidden"
    />
  );
}
