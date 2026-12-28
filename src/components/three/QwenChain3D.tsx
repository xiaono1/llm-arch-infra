import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  buildQwen35VerticalChain,
  type ChainEdgeInfo,
  type ChainNodeInfo,
} from '../../data/qwen35Chain';

// =============================================================================
// LIGHTWEIGHT 2× HI-DPI WEBGL SPRITE FACTORY
// =============================================================================
function createPillSprite(
  mainText: string,
  subText: string | undefined,
  accentHex: string,
  worldH = 0.72,
  emphasized = false
): { sprite: THREE.Sprite; tex: THREE.CanvasTexture; mat: THREE.SpriteMaterial } {
  const scale = 2;
  const fontMain = `600 ${Math.round(13 * scale)}px "JetBrains Mono", "Inter", sans-serif`;
  const fontSub = `500 ${Math.round(11 * scale)}px "JetBrains Mono", monospace`;

  const measureCanvas = document.createElement('canvas');
  const mctx = measureCanvas.getContext('2d')!;
  mctx.font = fontMain;
  const wMain = mctx.measureText(mainText).width;
  mctx.font = fontSub;
  const wSub = subText ? mctx.measureText(subText).width + 10 * scale : 0;

  const padX = 11 * scale;
  const dotW = 10 * scale;
  const h = Math.ceil(28 * scale);
  const w = Math.ceil(padX * 2 + dotW + wMain + wSub);

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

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

export type KvSimPreset = 'auto' | '4K' | '64K' | '256K' | '1M';

interface QwenChain3DProps {
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  scaleByParams: boolean;
  showKvSim: boolean;
  kvPreset: KvSimPreset;
  onAutoKvStep?: (blockCount: number) => void;
  resetSignal: number;
}

export default function QwenChain3D({
  selectedId,
  onSelect,
  scaleByParams,
  showKvSim,
  kvPreset,
  onAutoKvStep,
  resetSignal,
}: QwenChain3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [webglError, setWebglError] = useState(false);

  const chainData = useMemo(
    () => buildQwen35VerticalChain(scaleByParams),
    [scaleByParams]
  );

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
      // alpha: false + opaque scene.background unlocks Chrome's direct scanout fast-path on Windows/iGPUs!
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: 'default',
      });
    } catch {
      setWebglError(true);
      return;
    }

    // Cap DPR at 1.25 to cut MSAA fragment load by ~60% on integrated GPUs while keeping crisp edges
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.NoToneMapping;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x08090d);

    const { nodes, edges, groups, outerRepeat } = chainData;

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
      260
    );
    const halfFovRad = THREE.MathUtils.degToRad(34 / 2);
    const fitDist = (span.y * (showKvSim ? 1.18 : 1.1)) / (2 * Math.tan(halfFovRad));
    const DEFAULT_TARGET = new THREE.Vector3(showKvSim ? 0.6 : -0.65, center.y, 0);
    const DEFAULT_CAM = new THREE.Vector3(
      DEFAULT_TARGET.x + fitDist * 0.2,
      center.y + fitDist * 0.03,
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
    controls.maxDistance = 78;

    scene.add(new THREE.AmbientLight(0xdce4f0, 0.94));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.02);
    keyLight.position.set(10, 18, 18);
    scene.add(keyLight);

    // Subtle back grid
    const gridSize = Math.ceil(span.y + 8);
    const backGrid = new THREE.GridHelper(gridSize, 18, 0x181e2c, 0x10141c);
    backGrid.rotation.x = Math.PI / 2;
    backGrid.position.set(0, center.y, -2.4);
    scene.add(backGrid);

    const disposableTextures: THREE.Texture[] = [];
    const disposableGeoms: THREE.BufferGeometry[] = [];
    const disposableMats: THREE.Material[] = [];

    // =========================================================================
    // 1. LEFT-SIDE OUTER "3:1 重复 × 15 次" BRACKET + PER-LAYER FRAMES
    // =========================================================================
    const frameMinX = scaleByParams ? -2.35 : -1.55;
    const frameMaxX = scaleByParams ? 3.35 : 2.58;

    // Place outer repeat bracket cleanly on the LEFT side (-X), outside the left node pills
    {
      const bx = scaleByParams ? -5.65 : -4.45;
      const hook = 0.36;
      const bracketGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(bx + hook, outerRepeat.maxY, 0),
        new THREE.Vector3(bx, outerRepeat.maxY, 0),
        new THREE.Vector3(bx, outerRepeat.minY, 0),
        new THREE.Vector3(bx + hook, outerRepeat.minY, 0),
      ]);
      const bracketMat = new THREE.LineBasicMaterial({ color: 0x3b9673 });
      disposableGeoms.push(bracketGeom);
      disposableMats.push(bracketMat);
      scene.add(new THREE.Line(bracketGeom, bracketMat));

      const midY = (outerRepeat.maxY + outerRepeat.minY) / 2;
      const { sprite, tex, mat } = createPillSprite(
        outerRepeat.title,
        outerRepeat.sub,
        '#52C79A',
        0.8,
        true
      );
      disposableTextures.push(tex);
      disposableMats.push(mat);
      sprite.position.set(bx - sprite.scale.x / 2 - 0.3, midY, 0);
      scene.add(sprite);
    }

    // Per-Layer CAD Blueprint Enclosures: solid 90° corner L-brackets + ISO long-dash-dot (—— · —— · ——)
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

      const cornerArm = Math.min(0.36, len * 0.22);
      out.push(x1, y1, z, x1 + ux * cornerArm, y1 + uy * cornerArm, z);
      out.push(x2 - ux * cornerArm, y2 - uy * cornerArm, z, x2, y2, z);

      const start = cornerArm + 0.14;
      const end = len - cornerArm - 0.14;
      if (end <= start) return;

      const pattern: [number, boolean][] = [
        [0.07, true],
        [0.14, false],
        [0.58, true],
        [0.14, false],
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

    groups.forEach((g) => {
      const col = new THREE.Color(g.color);
      const z = -1.05;
      const segs: number[] = [];
      appendDashDotSpan(segs, frameMinX, g.maxY, frameMaxX, g.maxY, z);
      appendDashDotSpan(segs, frameMaxX, g.maxY, frameMaxX, g.minY, z);
      appendDashDotSpan(segs, frameMaxX, g.minY, frameMinX, g.minY, z);
      appendDashDotSpan(segs, frameMinX, g.minY, frameMinX, g.maxY, z);

      const outlineGeom = new THREE.BufferGeometry();
      outlineGeom.setAttribute('position', new THREE.Float32BufferAttribute(segs, 3));
      const outlineMat = new THREE.LineBasicMaterial({
        color: col.clone().multiplyScalar(0.88),
        transparent: true,
        opacity: 0.72,
      });
      disposableGeoms.push(outlineGeom);
      disposableMats.push(outlineMat);
      scene.add(new THREE.LineSegments(outlineGeom, outlineMat));

      const { sprite, tex, mat } = createPillSprite(
        g.title,
        scaleByParams ? g.paramBadge : undefined,
        g.color,
        0.52,
        false
      );
      disposableTextures.push(tex);
      disposableMats.push(mat);
      // Pin cleanly onto the top-right frame border so DecoderLayer frame title is clearly distinct from inner GDN/GQA blocks
      sprite.position.set(frameMaxX - sprite.scale.x / 2 - 0.1, g.maxY + 0.02, -0.6);
      scene.add(sprite);
    });

    // =========================================================================
    // 2. OPAQUE LAMBERT 3D BLOCKS + CASCADED MTP ×1–3 DEPTH STACK
    // =========================================================================
    interface NodeVis {
      info: ChainNodeInfo;
      fillMat: THREE.MeshLambertMaterial;
      haloMat: THREE.LineBasicMaterial;
      sprite?: THREE.Sprite;
      baseSpriteScale?: THREE.Vector3;
    }

    const nodeMap = new Map<string, ChainNodeInfo>();
    nodes.forEach((n) => nodeMap.set(n.id, n));

    const pickables: THREE.Object3D[] = [];
    const nodeVisMap = new Map<string, NodeVis>();
    const addSphereGeom = new THREE.SphereGeometry(0.13, 8, 8);
    disposableGeoms.push(addSphereGeom);
    const invisibleHitMat = new THREE.MeshBasicMaterial({
      visible: false,
    });
    disposableMats.push(invisibleHitMat);

    // Instanced Multi-Expert MoE tracking (512 true 3D stacked cubes per layer: 16 × 4 × 8!)
    interface ExpertInstanceSpec {
      layerIdx: number;
      cellIdx: number;
      pos: THREE.Vector3;
      cubeEdge: number;
    }
    const routedExpertInstances: ExpertInstanceSpec[] = [];
    const sharedExpertInstances: { pos: THREE.Vector3; scale: THREE.Vector3 }[] = [];
    let moeLayerCounter = 0;

    nodes.forEach((info) => {
      const grp = new THREE.Group();
      grp.position.set(...info.pos);
      const [w, h, d] = info.size;
      const col = new THREE.Color(info.color);

      const hitGeom = new THREE.BoxGeometry(
        Math.max(w, 0.72) + 0.16,
        Math.max(h, 0.34) + 0.14,
        Math.max(d, 0.6) + 0.16
      );
      disposableGeoms.push(hitGeom);
      const hit = new THREE.Mesh(hitGeom, invisibleHitMat);
      hit.userData = { nodeId: info.id };
      grp.add(hit);
      pickables.push(hit);

      // Keep solid architectural blocks OPAQUE (transparent: false) to eliminate WebGL overdraw!
      const isTranslucent = info.kind === 'io' || info.kind === 'norm';
      const fillMat = new THREE.MeshLambertMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: info.kind === 'add' ? 0.32 : 0.14,
        transparent: isTranslucent,
        opacity: info.kind === 'io' ? 0.24 : info.kind === 'norm' ? 0.58 : 1.0,
        depthWrite: !isTranslucent,
      });
      disposableMats.push(fillMat);

      if (info.kind === 'add') {
        grp.add(new THREE.Mesh(addSphereGeom, fillMat));
      } else if (info.kind === 'moe') {
        // Multi-Expert MoE carrier frame + 1 Shared Expert (gold) + 6×3 Routed Experts (sparse active terracotta!)
        const frameGeom = new THREE.EdgesGeometry(new THREE.BoxGeometry(w, h, d));
        const frameMat = new THREE.LineBasicMaterial({ color: 0x8f563d });
        disposableGeoms.push(frameGeom);
        disposableMats.push(frameMat);
        grp.add(new THREE.LineSegments(frameGeom, frameMat));

        const layerIdx = moeLayerCounter++;
        // True 3D stacked cube array: 16 (X) × 4 (Y) × 8 (Z) = 512 exact 1:1:1 routed expert cubes!
        const cols = 16;
        const stacks = 4;
        const depths = 8;
        const padX = w * 0.04;
        const padY = h * 0.08;
        const padZ = d * 0.06;

        // Compact golden Shared Expert cube on the front-left (proportional, not oversized!)
        const gridWAvail = w - padX * 2;
        const gridHAvail = h - padY * 2;
        const gridDAvail = d - padZ * 2;
        const cubePitch = Math.min(
          (gridWAvail * 0.87) / cols,
          gridHAvail / stacks,
          gridDAvail / depths
        );
        const cubeEdge = cubePitch * 0.78;
        const sharedEdge = cubeEdge * 1.65;

        const totalRoutedW = cols * cubePitch;
        const totalRoutedH = stacks * cubePitch;
        const totalRoutedD = depths * cubePitch;
        const sharedGap = cubePitch * 0.7;
        const combinedW = sharedEdge + sharedGap + totalRoutedW;
        const leftEdgeX = -combinedW / 2;

        // 1× Compact Shared Expert cube (anchored cleanly at front-left center)
        sharedExpertInstances.push({
          pos: new THREE.Vector3(
            info.pos[0] + leftEdgeX + sharedEdge / 2,
            info.pos[1],
            info.pos[2] + totalRoutedD / 2 - sharedEdge / 2
          ),
          scale: new THREE.Vector3(sharedEdge, sharedEdge, sharedEdge),
        });

        // 16 × 4 × 8 = 512 true 3D stacked routed expert cubes
        const gridStartX = leftEdgeX + sharedEdge + sharedGap;
        const gridStartY = -totalRoutedH / 2;
        const gridStartZ = -totalRoutedD / 2;

        let cellIdx = 0;
        for (let y = 0; y < stacks; y++) {
          for (let z = 0; z < depths; z++) {
            for (let x = 0; x < cols; x++) {
              const cx = gridStartX + (x + 0.5) * cubePitch;
              const cy = gridStartY + (y + 0.5) * cubePitch;
              const cz = gridStartZ + (z + 0.5) * cubePitch;
              routedExpertInstances.push({
                layerIdx,
                cellIdx: cellIdx++,
                pos: new THREE.Vector3(info.pos[0] + cx, info.pos[1] + cy, info.pos[2] + cz),
                cubeEdge,
              });
            }
          }
        }
      } else if (info.kind === 'mtp') {
        // Optional single MTP module: semi-translucent body + dashed wireframe outline
        // clearly communicates "optional inference branch" (not mandatory!)
        const geom = new THREE.BoxGeometry(w, h, d);
        const edgeGeom = new THREE.EdgesGeometry(geom);
        const optMat = new THREE.MeshLambertMaterial({
          color: col,
          emissive: col,
          emissiveIntensity: 0.14,
          transparent: true,
          opacity: 0.36,
          depthWrite: false,
        });
        const dashedEdgeMat = new THREE.LineDashedMaterial({
          color: 0xe8987c,
          dashSize: 0.14,
          gapSize: 0.09,
        });
        disposableGeoms.push(geom, edgeGeom);
        disposableMats.push(optMat, dashedEdgeMat);

        grp.add(new THREE.Mesh(geom, optMat));
        const edgeLines = new THREE.LineSegments(edgeGeom, dashedEdgeMat);
        edgeLines.computeLineDistances();
        grp.add(edgeLines);
      } else {
        const geom = new THREE.BoxGeometry(w, h, d);
        const edgeGeom = new THREE.EdgesGeometry(geom);
        const edgeMat = new THREE.LineBasicMaterial({
          color: col.clone().lerp(new THREE.Color(0xffffff), 0.35),
        });
        disposableGeoms.push(geom, edgeGeom);
        disposableMats.push(edgeMat);
        grp.add(new THREE.Mesh(geom, fillMat));
        grp.add(new THREE.LineSegments(edgeGeom, edgeMat));
      }

      const haloGeom = new THREE.EdgesGeometry(
        new THREE.BoxGeometry(w + 0.18, h + 0.14, d + 0.18)
      );
      const haloMat = new THREE.LineBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
      });
      disposableGeoms.push(haloGeom);
      disposableMats.push(haloMat);
      grp.add(new THREE.LineSegments(haloGeom, haloMat));

      let sprite: THREE.Sprite | undefined;
      let baseSpriteScale: THREE.Vector3 | undefined;
      if (info.label) {
        const showSub = scaleByParams ? info.paramSubLabel : undefined;
        const built = createPillSprite(info.label, showSub, info.color, 0.74, false);
        disposableTextures.push(built.tex);
        disposableMats.push(built.mat);

        const isMtp = info.kind === 'mtp';
        const labelX = isMtp
          ? w / 2 + built.sprite.scale.x / 2 + 1.05
          : -(w / 2 + built.sprite.scale.x / 2 + 0.44);

        built.sprite.position.set(labelX, 0, 0);
        built.sprite.userData = { nodeId: info.id };
        pickables.push(built.sprite);
        grp.add(built.sprite);

        const tickStart = isMtp ? w / 2 + 0.72 : -w / 2;
        const tickEnd = isMtp ? tickStart + 0.28 : tickStart - 0.4;
        const tickGeom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(tickStart, 0, 0),
          new THREE.Vector3(tickEnd, 0, 0),
        ]);
        const tickMat = new THREE.LineBasicMaterial({
          color: col.clone().multiplyScalar(0.55),
        });
        disposableGeoms.push(tickGeom);
        disposableMats.push(tickMat);
        grp.add(new THREE.Line(tickGeom, tickMat));

        sprite = built.sprite;
        baseSpriteScale = built.sprite.scale.clone();
      }

      scene.add(grp);
      nodeVisMap.set(info.id, {
        info,
        fillMat,
        haloMat,
        sprite,
        baseSpriteScale,
      });
    });

    // Build lightweight InstancedMeshes for ALL MoE layers' 3D stacked cubes:
    // 1) Compact golden Shared Expert cubes (unlit bright gold)
    // 2) Dark matte idle routed expert cubes (512 per layer)
    // 3) Bright unlit glowing Top-10 active cubes (scaled 1.32× so they pop vividly without zooming in!)
    const unitBoxGeom = new THREE.BoxGeometry(1, 1, 1);
    disposableGeoms.push(unitBoxGeom);

    const sharedEdgeTex = createCubeEdgeTexture('#2BC468', '#BBF7D0', 6);
    const idleExpertTex = createCubeEdgeTexture('#3A2319', '#A86E4B', 8);
    const activeExpertTex = createCubeEdgeTexture('#FFAE63', '#FFF6E5', 9);
    disposableTextures.push(sharedEdgeTex, idleExpertTex, activeExpertTex);

    const sharedMat = new THREE.MeshBasicMaterial({ map: sharedEdgeTex });
    disposableMats.push(sharedMat);
    const sharedExpertMesh = new THREE.InstancedMesh(
      unitBoxGeom,
      sharedMat,
      Math.max(1, sharedExpertInstances.length)
    );
    const instMat4 = new THREE.Matrix4();
    const instQuat = new THREE.Quaternion();
    const instScaleVec = new THREE.Vector3();
    sharedExpertInstances.forEach((s, i) => {
      instMat4.compose(s.pos, instQuat, s.scale);
      sharedExpertMesh.setMatrixAt(i, instMat4);
    });
    sharedExpertMesh.instanceMatrix.needsUpdate = true;
    scene.add(sharedExpertMesh);

    const idleRoutedMat = new THREE.MeshLambertMaterial({
      map: idleExpertTex,
      color: 0xffffff,
      emissive: 0x24140e,
      emissiveIntensity: 0.35,
    });
    disposableMats.push(idleRoutedMat);
    const routedExpertMesh = new THREE.InstancedMesh(
      unitBoxGeom,
      idleRoutedMat,
      Math.max(1, routedExpertInstances.length)
    );
    routedExpertInstances.forEach((r, i) => {
      instScaleVec.set(r.cubeEdge, r.cubeEdge, r.cubeEdge);
      instMat4.compose(r.pos, instQuat, instScaleVec);
      routedExpertMesh.setMatrixAt(i, instMat4);
    });
    routedExpertMesh.instanceMatrix.needsUpdate = true;
    scene.add(routedExpertMesh);

    // Separate unlit bright luminous mesh for the exact Top-10 active routed cubes per layer (4 × 10 = 40 cubes)
    const activeRoutedMat = new THREE.MeshBasicMaterial({ map: activeExpertTex });
    disposableMats.push(activeRoutedMat);
    const activeExpertMesh = new THREE.InstancedMesh(
      unitBoxGeom,
      activeRoutedMat,
      Math.max(1, moeLayerCounter * 10)
    );

    // Helper: index = y * 128 + z * 16 + x (y∈0..3, z∈0..7 front is z=7, top is y=3)
    // Choose 10 exact indices per pattern biased toward outer visible faces (front z=7 / top y=3 / right x=15)
    // so every single glowing Top-10 cube is unmistakably visible even at default full-chain zoom!
    const idx3 = (x: number, y: number, z: number) => y * 128 + z * 16 + x;
    const sparseActivePatterns: number[][] = [
      [
        idx3(1, 3, 7), idx3(4, 2, 7), idx3(8, 3, 6), idx3(11, 1, 7), idx3(14, 3, 7),
        idx3(2, 0, 7), idx3(6, 3, 3), idx3(10, 3, 5), idx3(13, 2, 7), idx3(15, 1, 4),
      ],
      [
        idx3(0, 2, 7), idx3(3, 3, 5), idx3(6, 1, 7), idx3(9, 3, 7), idx3(12, 0, 7),
        idx3(15, 3, 6), idx3(2, 3, 7), idx3(7, 2, 7), idx3(11, 3, 2), idx3(14, 1, 7),
      ],
      [
        idx3(1, 1, 7), idx3(5, 3, 7), idx3(7, 0, 7), idx3(10, 2, 7), idx3(13, 3, 6),
        idx3(3, 3, 2), idx3(8, 3, 4), idx3(12, 1, 7), idx3(15, 2, 7), idx3(4, 3, 7),
      ],
      [
        idx3(2, 2, 7), idx3(5, 0, 7), idx3(9, 3, 4), idx3(11, 3, 7), idx3(14, 2, 7),
        idx3(0, 3, 6), idx3(6, 3, 7), idx3(8, 1, 7), idx3(13, 0, 7), idx3(15, 3, 3),
      ],
      [
        idx3(0, 0, 7), idx3(3, 2, 7), idx3(7, 3, 7), idx3(10, 1, 7), idx3(12, 3, 5),
        idx3(14, 3, 2), idx3(2, 3, 4), idx3(5, 1, 7), idx3(9, 2, 7), idx3(15, 0, 6),
      ],
    ];

    const applySparseExpertColors = (tick: number) => {
      let writeIdx = 0;
      for (let layer = 0; layer < moeLayerCounter; layer++) {
        const pat = sparseActivePatterns[(tick + layer) % sparseActivePatterns.length];
        const layerBase = layer * 512;
        for (let k = 0; k < pat.length; k++) {
          const inst = routedExpertInstances[layerBase + pat[k]];
          if (!inst) continue;
          const popEdge = inst.cubeEdge * 1.32;
          instScaleVec.set(popEdge, popEdge, popEdge);
          instMat4.compose(inst.pos, instQuat, instScaleVec);
          activeExpertMesh.setMatrixAt(writeIdx++, instMat4);
        }
      }
      activeExpertMesh.instanceMatrix.needsUpdate = true;
    };

    applySparseExpertColors(0);
    scene.add(activeExpertMesh);

    // =========================================================================
    // 2.5 RIGHT-SIDE KV CACHE & O(1) STATE SIMULATOR (ONLY WHEN showKvSim IS ON)
    // - L1–L3 (GDN): Fixed compact emerald State S_t cube (O(1), pulses in-place!)
    // - L4 (GQA): Dynamic PagedAttention-style ice-blue KV Cache blocks growing rightward (O(N))
    //             + bright HBM Read-Back scan pulse sweeping back into GQA!
    // =========================================================================
    const KV_MAX_BLOCKS = 16;
    const KV_BLOCK_PITCH = 0.34;
    const kvStartX = frameMaxX + 0.85;
    let kvBlocksMesh: THREE.InstancedMesh | null = null;
    let kvScanBall: THREE.Mesh | null = null;
    let gqaY = 0;
    let gqaRightEdgeX = 1.1;
    const gdnStateMats: THREE.MeshLambertMaterial[] = [];
    const gdnStateMeshes: THREE.Mesh[] = [];
    const gdnScanTracks: { ball: THREE.Mesh; startX: number; endX: number; y: number }[] = [];

    if (showKvSim) {
      const gdnMixers = nodes.filter((n) => n.kind === 'gdn');
      const gqaMixer = nodes.find((n) => n.kind === 'gqa');

      // 3× GDN Fixed O(1) State Cubes + labels + O(1) scan balls riding dead-center on each conduit!
      const stateCubeGeom = new THREE.BoxGeometry(0.56, 0.44, 0.56);
      const stateEdgeGeom = new THREE.EdgesGeometry(stateCubeGeom);
      const stateEdgeMat = new THREE.LineBasicMaterial({ color: 0x6ee7b7 });
      const gdnBallGeom = new THREE.SphereGeometry(0.095, 8, 8);
      const gdnBallMat = new THREE.MeshBasicMaterial({
        color: 0xc6ffea,
        depthTest: false,
      });
      disposableGeoms.push(stateCubeGeom, stateEdgeGeom, gdnBallGeom);
      disposableMats.push(stateEdgeMat, gdnBallMat);

      gdnMixers.forEach((m, idx) => {
        const sMat = new THREE.MeshLambertMaterial({
          color: 0x26785c,
          emissive: 0x34d399,
          emissiveIntensity: 0.22,
        });
        disposableMats.push(sMat);
        gdnStateMats.push(sMat);

        const cubeCenterX = kvStartX + 0.32;
        const cube = new THREE.Mesh(stateCubeGeom, sMat);
        cube.position.set(cubeCenterX, m.pos[1], 0);
        const edges = new THREE.LineSegments(stateEdgeGeom, stateEdgeMat);
        cube.add(edges);
        scene.add(cube);
        gdnStateMeshes.push(cube);

        // Connecting conduit from GDN block to O(1) State Cube
        const gdnRightX = m.pos[0] + m.size[0] / 2;
        const cGeom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(gdnRightX, m.pos[1], 0),
          new THREE.Vector3(cubeCenterX, m.pos[1], 0),
        ]);
        const cMat = new THREE.LineDashedMaterial({
          color: 0x52c79a,
          dashSize: 0.14,
          gapSize: 0.1,
        });
        disposableGeoms.push(cGeom);
        disposableMats.push(cMat);
        const cLine = new THREE.Line(cGeom, cMat);
        cLine.computeLineDistances();
        scene.add(cLine);

        // Fast O(1) state read/write scan ball riding dead-center ON the conduit line (y = m.pos[1], z = 0)
        const sBall = new THREE.Mesh(gdnBallGeom, gdnBallMat);
        sBall.position.set(cubeCenterX, m.pos[1], 0);
        sBall.renderOrder = 15;
        scene.add(sBall);
        gdnScanTracks.push({
          ball: sBall,
          startX: gdnRightX,
          endX: cubeCenterX,
          y: m.pos[1],
        });

        // Label only on top GDN State cube (L1) to keep the right side clean & uncluttered
        if (idx === 0) {
          const { sprite, tex, mat } = createPillSprite(
            'State Sₜ',
            'O(1) 恒定 2MB/层',
            '#52C79A',
            0.62,
            false
          );
          disposableTextures.push(tex);
          disposableMats.push(mat);
          sprite.position.set(kvStartX + 0.9 + sprite.scale.x / 2, m.pos[1], 0);
          scene.add(sprite);
        }
      });

      // Layer 4 (GQA): Growing O(N) Paged KV Cache Track + 16 Instanced Blocks + On-Line HBM Scan Ball
      if (gqaMixer) {
        gqaY = gqaMixer.pos[1];
        gqaRightEdgeX = gqaMixer.pos[0] + gqaMixer.size[0] / 2;

        // Dashed track rail showing max 1M capacity slot (y = gqaY, z = 0)
        const trackEnd = kvStartX + KV_MAX_BLOCKS * KV_BLOCK_PITCH;
        const railGeom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(gqaRightEdgeX, gqaY, 0),
          new THREE.Vector3(trackEnd, gqaY, 0),
        ]);
        const railMat = new THREE.LineDashedMaterial({
          color: 0x6b9bd2,
          dashSize: 0.14,
          gapSize: 0.1,
        });
        disposableGeoms.push(railGeom);
        disposableMats.push(railMat);
        const railLine = new THREE.Line(railGeom, railMat);
        railLine.computeLineDistances();
        scene.add(railLine);

        // 16 Instanced Paged KV Cache Blocks (1 single draw call!)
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

        // Bright HBM Read-Back Scan Ball riding DEAD-CENTER ON the dashed rail line (y = gqaY, z = 0)!
        const scanGeom = new THREE.SphereGeometry(0.11, 14, 12);
        const scanMat = new THREE.MeshBasicMaterial({
          color: 0xd8f3ff,
          depthTest: false,
        });
        disposableGeoms.push(scanGeom);
        disposableMats.push(scanMat);
        kvScanBall = new THREE.Mesh(scanGeom, scanMat);
        kvScanBall.position.set(kvStartX, gqaY, 0);
        kvScanBall.renderOrder = 15;
        scene.add(kvScanBall);

        // KV Cache O(N) label cleanly above the track
        const { sprite, tex, mat } = createPillSprite(
          'KV Cache',
          'O(N) 随长度生长',
          '#7EA8E8',
          0.64,
          true
        );
        disposableTextures.push(tex);
        disposableMats.push(mat);
        sprite.position.set(kvStartX + 1.55, gqaY + 0.72, 0);
        scene.add(sprite);
      }
    }

    // =========================================================================
    // 3. BATCHED LINES + PRE-BAKED O(1) PARTICLE LUT + TRUE PRE-NORM RESIDUALS
    // =========================================================================
    const LUT_STEPS = 24;
    interface ParticleLUT {
      coords: Float32Array; // (LUT_STEPS + 1) * 3 floats — O(1) lookup, ZERO getPointAt()!
      phase: number;
      speed: number;
      scale: number;
      color: THREE.Color;
    }

    const particles: ParticleLUT[] = [];
    const arrowTransforms: { pos: THREE.Vector3; quat: THREE.Quaternion; color: THREE.Color }[] = [];
    const mainSegPositions: number[] = [];
    const resSegPositions: number[] = [];
    const upVec = new THREE.Vector3(0, 1, 0);

    edges.forEach((edge: ChainEdgeInfo, idx: number) => {
      const src = nodeMap.get(edge.from);
      const tgt = nodeMap.get(edge.to);
      if (!src || !tgt) return;

      const pA = new THREE.Vector3(...src.pos);
      const pB = new THREE.Vector3(...tgt.pos);
      let curve: THREE.Curve<THREE.Vector3>;

      if (edge.kind === 'residual') {
        // TRUE Pre-Norm residual origin:
        // - If branching from a previous Add sphere (a1 -> a2): start cleanly at right side of a1 BEFORE n2!
        // - If branching from prev layer (Embed or previous a2 -> a1): tap off the trunk right ABOVE n1!
        const startY =
          src.kind === 'add'
            ? pA.y
            : pA.y - src.size[1] / 2 - 0.16;
        const startX = src.kind === 'add' ? pA.x + src.size[0] / 2 : 0;
        const start = new THREE.Vector3(startX, startY, pA.z);
        const end = new THREE.Vector3(pB.x + tgt.size[0] / 2, pB.y, pB.z);
        const outX = edge.arcOutX ?? 2.0;
        curve = new THREE.CubicBezierCurve3(
          start,
          new THREE.Vector3(outX, start.y, start.z),
          new THREE.Vector3(outX, end.y, end.z),
          end
        );
      } else if (edge.kind === 'reuse') {
        const start = new THREE.Vector3(pA.x - src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x + tgt.size[0] / 2, pB.y, pB.z);
        curve = new THREE.LineCurve3(start, end);
      } else if (edge.kind === 'chain') {
        // Sequential recursive ×k self-chain loop on the right of MTP (h_t -> h_t^1 -> ... -> h_t^k)
        const rx = pA.x + src.size[0] / 2;
        const start = new THREE.Vector3(rx, pA.y - src.size[1] * 0.32, pA.z);
        const end = new THREE.Vector3(rx, pA.y + src.size[1] * 0.32, pA.z);
        curve = new THREE.CubicBezierCurve3(
          start,
          new THREE.Vector3(rx + 0.95, start.y - 0.38, pA.z),
          new THREE.Vector3(rx + 0.95, end.y + 0.38, pA.z),
          end
        );
      } else if (edge.kind === 'optional' || Math.abs(pA.x - pB.x) > 0.5) {
        const start = new THREE.Vector3(pA.x + src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x, pB.y + tgt.size[1] / 2, pB.z);
        curve = new THREE.QuadraticBezierCurve3(
          start,
          new THREE.Vector3(end.x, start.y, start.z),
          end
        );
      } else {
        const start = new THREE.Vector3(pA.x, pA.y - src.size[1] / 2, pA.z);
        const end = new THREE.Vector3(pB.x, pB.y + tgt.size[1] / 2, pB.z);
        curve = new THREE.LineCurve3(start, end);
      }

      const hex =
        edge.kind === 'residual'
          ? 0xb591df
          : edge.kind === 'reuse'
          ? 0xe8b866
          : edge.kind === 'optional' || edge.kind === 'chain'
          ? 0xd97757
          : 0x5bb3d1;

      // Pre-bake LUT once (used for both batched LineSegments AND zero-cost particle animation)
      const sampled = curve.getPoints(LUT_STEPS);
      const coords = new Float32Array((LUT_STEPS + 1) * 3);
      for (let s = 0; s <= LUT_STEPS; s++) {
        coords[s * 3] = sampled[s].x;
        coords[s * 3 + 1] = sampled[s].y;
        coords[s * 3 + 2] = sampled[s].z;
      }

      if (edge.kind === 'reuse' || edge.kind === 'optional' || edge.kind === 'chain') {
        const lineGeom = new THREE.BufferGeometry().setFromPoints(sampled);
        const lineMat = new THREE.LineDashedMaterial({
          color: hex,
          dashSize: 0.16,
          gapSize: 0.11,
        });
        disposableGeoms.push(lineGeom);
        disposableMats.push(lineMat);
        const lineObj = new THREE.Line(lineGeom, lineMat);
        lineObj.computeLineDistances();
        scene.add(lineObj);
      } else {
        const bucket = edge.kind === 'residual' ? resSegPositions : mainSegPositions;
        const stepStride = edge.kind === 'residual' ? 1 : LUT_STEPS; // straight lines only need 1 segment!
        for (let s = 0; s < LUT_STEPS; s += stepStride) {
          const next = Math.min(s + stepStride, LUT_STEPS);
          bucket.push(
            sampled[s].x, sampled[s].y, sampled[s].z,
            sampled[next].x, sampled[next].y, sampled[next].z
          );
        }
      }

      const endPt = sampled[LUT_STEPS];
      const prevPt = sampled[LUT_STEPS - 1];
      const tangent = endPt.clone().sub(prevPt).normalize();
      arrowTransforms.push({
        pos: endPt.clone().addScaledVector(tangent, -0.09),
        quat: new THREE.Quaternion().setFromUnitVectors(upVec, tangent),
        color: new THREE.Color(hex),
      });

      const isMain = edge.kind === 'data';
      const pColor = new THREE.Color(
        isMain
          ? 0xbef2ff
          : edge.kind === 'reuse'
          ? 0xf5d08a
          : edge.kind === 'optional' || edge.kind === 'chain'
          ? 0xf09d7e
          : 0xd6b4fc
      );
      const pScale = isMain ? 1.38 : 0.85;
      const pSpeed = isMain ? 0.56 : edge.kind === 'chain' ? 0.42 : 0.32;
      particles.push({
        coords,
        phase: (idx * 0.23) % 1,
        speed: pSpeed,
        scale: pScale,
        color: pColor,
      });
      if (isMain && curve.getLength() > 0.62) {
        particles.push({
          coords,
          phase: ((idx * 0.23) + 0.5) % 1,
          speed: pSpeed,
          scale: pScale,
          color: pColor,
        });
      }
    });

    // 2 batched LineSegments draw calls for ALL main & residual edges (instead of 35+ draw calls!)
    if (mainSegPositions.length > 0) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(mainSegPositions, 3));
      const m = new THREE.LineBasicMaterial({ color: 0x5bb3d1 });
      disposableGeoms.push(g);
      disposableMats.push(m);
      scene.add(new THREE.LineSegments(g, m));
    }
    if (resSegPositions.length > 0) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(resSegPositions, 3));
      const m = new THREE.LineBasicMaterial({ color: 0x7a629c });
      disposableGeoms.push(g);
      disposableMats.push(m);
      scene.add(new THREE.LineSegments(g, m));
    }

    // Single InstancedMesh for ALL cone arrowheads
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

    // Single InstancedMesh for ALL flowing data balls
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
    // 5. ZERO-ALLOCATION O(1) RENDER LOOP (30fps PASSIVE / 60fps INTERACTIVE)
    // =========================================================================
    let playT = 0;
    let lastFrameTime = performance.now();
    let lastReset = resetRef.current;
    let resetting = false;
    let lastExpertTick = 0;
    let lastReportedKvBlocks = -1;
    let prevKvPreset = stateRef.current.kvPreset;
    let autoKvBlocks = 1;
    let kvScanDir: -1 | 1 = -1; // -1: HBM read (tail -> GQA), +1: append write (GQA -> tail)
    let kvScanX = kvStartX + 0.16;
    let kvBallCurScale = 0.45;
    const KV_READ_SPEED = 7.5; // Constant HBM read bandwidth velocity (world units/sec)
    const KV_WRITE_SPEED = 10.5; // New token KV write-out velocity (world units/sec)
    const kvMat4 = new THREE.Matrix4();
    const kvPosVec = new THREE.Vector3();
    const kvScaleVec = new THREE.Vector3();
    const kvZeroScale = new THREE.Vector3(0, 0, 0);
    const gdnBaseColor = new THREE.Color(0x1d684f);
    const gdnFlashColor = new THREE.Color(0x86efac);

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

      // Hop sparse active MoE experts every 1.5s (1 lightweight instanceColor buffer upload, 0 geometry cost)
      const expertTick = Math.floor(playT / 1.5);
      if (expertTick !== lastExpertTick) {
        lastExpertTick = expertTick;
        applySparseExpertColors(expertTick);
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
        const targetEmissive = isSel ? 0.5 : isHov ? 0.34 : nv.info.kind === 'add' ? 0.32 : 0.14;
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

      // Update Right-Side KV Cache Simulator (when enabled)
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

        // HBM Read/Write Oscillating Scan Ball riding DEAD-CENTER ON the KV rail line (y = gqaY, z = 0)!
        // 1. Read pass (-1): sweeps full KV Cache -> GQA (time grows O(N) with context length!)
        // 2. Write pass (+1): bounces GQA -> tail; in 'auto' mode, deposits the next KV block UPON ARRIVAL!
        // 3. Ball diameter itself swells smoothly as KV Cache grows (visualizing growing HBM payload!)
        let syncU = 0;
        if (kvScanBall) {
          const isGrowingAuto = preset === 'auto' && autoKvBlocks < KV_MAX_BLOCKS;
          const rightTargetX = isGrowingAuto
            ? kvStartX + 0.16 + autoKvBlocks * KV_BLOCK_PITCH
            : kvStartX + 0.16 + (activeBlocks - 1) * KV_BLOCK_PITCH;

          if (kvScanX > rightTargetX) kvScanX = rightTargetX;
          if (kvScanX < gqaRightEdgeX) kvScanX = gqaRightEdgeX;

          if (kvScanDir === -1) {
            kvScanX -= KV_READ_SPEED * dt;
            if (kvScanX <= gqaRightEdgeX) {
              if (preset === 'auto' && autoKvBlocks >= KV_MAX_BLOCKS) {
                // Final max-length read arrives at GQA: end cycle here without bouncing back!
                autoKvBlocks = 1;
                activeBlocks = 1;
                kvScanX = kvStartX + 0.16;
                kvBallCurScale = 0.45;
                kvScanDir = -1;
              } else {
                kvScanX = gqaRightEdgeX;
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

          const span = Math.max(0.001, rightTargetX - gqaRightEdgeX);
          syncU = THREE.MathUtils.clamp((kvScanX - gqaRightEdgeX) / span, 0, 1);

          // Exponential perception curve (0.45x at 4K -> 3.24x at 1M) so the second half grows
          // just as noticeably as the first half instead of plateauing perceptually!
          const kvFrac = (activeBlocks - 1) / (KV_MAX_BLOCKS - 1);
          const targetBallScale = 0.45 * Math.pow(7.2, kvFrac);
          kvBallCurScale = THREE.MathUtils.lerp(kvBallCurScale, targetBallScale, 0.16);
          kvScanBall.scale.set(kvBallCurScale, kvBallCurScale, kvBallCurScale);
          kvScanBall.position.set(kvScanX, gqaY, 0);
        }

        // Synchronize all 3 GDN State scan balls & crisp in-place update flashes with GQA's decode cadence!
        // Sharp peaked flash right when syncU -> 1 (as the scan ball writes updated State S_t in-place)
        const hitFlash = Math.pow(syncU, 3);
        const gdnPulse = 0.12 + hitFlash * 1.15;
        const gdnCubeScale = 1 + hitFlash * 0.14;
        for (let i = 0; i < gdnStateMats.length; i++) {
          gdnStateMats[i].color.copy(gdnBaseColor).lerp(gdnFlashColor, hitFlash * 0.85);
          gdnStateMats[i].emissiveIntensity = gdnPulse;
          gdnStateMeshes[i].scale.set(gdnCubeScale, gdnCubeScale, gdnCubeScale);
        }
        for (let i = 0; i < gdnScanTracks.length; i++) {
          const tr = gdnScanTracks[i];
          const x = tr.startX + syncU * (tr.endX - tr.startX);
          tr.ball.position.set(x, tr.y, 0);
        }

        if (activeBlocks !== lastReportedKvBlocks) {
          lastReportedKvBlocks = activeBlocks;
          for (let b = 0; b < KV_MAX_BLOCKS; b++) {
            if (b < activeBlocks) {
              kvPosVec.set(kvStartX + 0.16 + b * KV_BLOCK_PITCH, gqaY, 0);
              kvScaleVec.set(1, 1, 1);
              kvMat4.compose(kvPosVec, idQuat, kvScaleVec);
            } else {
              kvPosVec.set(kvStartX, gqaY, 0);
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

      // Pure O(1) Float32Array interpolation for ALL particles (100× faster than Curve.getPointAt!)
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

    function startLoop() {
      if (loopRunning || !isVisibleInViewport) return;
      loopRunning = true;
      lastFrameTime = performance.now();
      animId = requestAnimationFrame(step);
    }

    startLoop();

    return () => {
      loopRunning = false;
      if (animId) cancelAnimationFrame(animId);
      io.disconnect();
      resizeObserver.disconnect();
      controls.removeEventListener('start', onControlsStart);
      controls.removeEventListener('end', onControlsEnd);
      renderer.domElement.removeEventListener('mousedown', onMouseDownPreventMiddle);
      renderer.domElement.removeEventListener('auxclick', onAuxClick);
      renderer.domElement.removeEventListener('pointerdown', onDown);
      renderer.domElement.removeEventListener('pointerup', onUp);
      renderer.domElement.removeEventListener('pointermove', onMove);
      disposableTextures.forEach((t) => t.dispose());
      disposableGeoms.forEach((g) => g.dispose());
      disposableMats.forEach((m) => m.dispose());
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [chainData, scaleByParams, showKvSim]);

  if (webglError) {
    return (
      <div className="h-[600px] flex items-center justify-center text-[13px] text-[#9399A2]">
        当前浏览器暂不支持 WebGL 3D 渲染。
      </div>
    );
  }

  return (
    <div className="relative w-full h-[580px] sm:h-[640px] overflow-hidden select-none bg-[#08090D]">
      <div ref={containerRef} className="w-full h-full" />
    </div>
  );
}
