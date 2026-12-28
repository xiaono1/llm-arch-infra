import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  buildQwen35VerticalChain,
  type ChainEdgeInfo,
  type ChainNodeInfo,
} from '../../data/qwen35Chain';

// =============================================================================
// LIGHTWEIGHT 2.5× HI-DPI WEBGL SPRITE FACTORY (1 texture per node -> -70% VRAM)
// =============================================================================
function createPillSprite(
  mainText: string,
  subText: string | undefined,
  accentHex: string,
  worldH = 0.72,
  emphasized = false
): { sprite: THREE.Sprite; tex: THREE.CanvasTexture; mat: THREE.SpriteMaterial } {
  const scale = 2.5;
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

interface QwenChain3DProps {
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  scaleByParams: boolean;
  isPlaying: boolean;
  resetSignal: number;
}

export default function QwenChain3D({
  selectedId,
  onSelect,
  scaleByParams,
  isPlaying,
  resetSignal,
}: QwenChain3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [webglError, setWebglError] = useState(false);

  const chainData = useMemo(
    () => buildQwen35VerticalChain(scaleByParams),
    [scaleByParams]
  );

  const stateRef = useRef({
    selectedId,
    hoveredId,
    isPlaying,
    onSelect,
  });
  stateRef.current = {
    selectedId,
    hoveredId,
    isPlaying,
    onSelect,
  };

  const resetRef = useRef(0);
  const wakeLoopRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    resetRef.current = resetSignal;
    wakeLoopRef.current?.();
  }, [resetSignal]);

  useEffect(() => {
    wakeLoopRef.current?.();
  }, [selectedId, hoveredId, isPlaying]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'default',
      });
    } catch {
      setWebglError(true);
      return;
    }

    // Cap pixel ratio at 1.5 for crisp visuals + 44% less GPU fillrate on HiDPI integrated GPUs
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.NoToneMapping;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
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
    const fitDist = (span.y * 1.1) / (2 * Math.tan(halfFovRad));
    const DEFAULT_TARGET = new THREE.Vector3(0.45, center.y, 0);
    const DEFAULT_CAM = new THREE.Vector3(
      fitDist * 0.24,
      center.y + fitDist * 0.03,
      fitDist * 1.0
    );
    camera.position.copy(DEFAULT_CAM);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.enablePan = true;
    controls.screenSpacePanning = true;
    controls.target.copy(DEFAULT_TARGET);
    controls.minDistance = 8;
    controls.maxDistance = 78;

    // Lightweight 2-light rig (fast with MeshLambertMaterial on low-end GPUs)
    scene.add(new THREE.AmbientLight(0xdce4f0, 0.92));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.05);
    keyLight.position.set(10, 18, 18);
    scene.add(keyLight);

    // Subtle back grid
    const gridSize = Math.ceil(span.y + 8);
    const backGrid = new THREE.GridHelper(gridSize, 20, 0x1a2130, 0x11151d);
    backGrid.rotation.x = Math.PI / 2;
    backGrid.position.set(0, center.y, -2.2);
    const gMats = Array.isArray(backGrid.material) ? backGrid.material : [backGrid.material];
    gMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.24;
    });
    scene.add(backGrid);

    const disposableTextures: THREE.Texture[] = [];
    const disposableGeoms: THREE.BufferGeometry[] = [];
    const disposableMats: THREE.Material[] = [];

    // =========================================================================
    // 1. OUTER "3:1 重复 × 15 次（共 60 层）" BRACKET + PER-LAYER FRAMES
    // =========================================================================
    const frameMinX = scaleByParams ? -2.35 : -1.55;
    const frameMaxX = scaleByParams ? 3.1 : 2.35;

    {
      const bx = frameMaxX + 0.55;
      const hook = 0.34;
      const bracketGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(bx - hook, outerRepeat.maxY, 0),
        new THREE.Vector3(bx, outerRepeat.maxY, 0),
        new THREE.Vector3(bx, outerRepeat.minY, 0),
        new THREE.Vector3(bx - hook, outerRepeat.minY, 0),
      ]);
      const bracketMat = new THREE.LineBasicMaterial({
        color: 0x52c79a,
        transparent: true,
        opacity: 0.72,
      });
      disposableGeoms.push(bracketGeom);
      disposableMats.push(bracketMat);
      scene.add(new THREE.Line(bracketGeom, bracketMat));

      const midY = (outerRepeat.maxY + outerRepeat.minY) / 2;
      const { sprite, tex, mat } = createPillSprite(
        outerRepeat.title,
        outerRepeat.sub,
        '#52C79A',
        0.84,
        true
      );
      disposableTextures.push(tex);
      disposableMats.push(mat);
      sprite.position.set(bx + sprite.scale.x / 2 + 0.3, midY, 0);
      scene.add(sprite);
    }

    groups.forEach((g) => {
      const col = new THREE.Color(g.color);
      const z = -1.25;

      const planeGeom = new THREE.PlaneGeometry(frameMaxX - frameMinX, g.maxY - g.minY);
      const planeMat = new THREE.MeshBasicMaterial({
        color: col,
        transparent: true,
        opacity: 0.032,
        depthWrite: false,
      });
      disposableGeoms.push(planeGeom);
      disposableMats.push(planeMat);
      const plane = new THREE.Mesh(planeGeom, planeMat);
      plane.position.set((frameMinX + frameMaxX) / 2, (g.minY + g.maxY) / 2, z - 0.02);
      scene.add(plane);

      const outlineGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(frameMinX, g.maxY, z),
        new THREE.Vector3(frameMaxX, g.maxY, z),
        new THREE.Vector3(frameMaxX, g.minY, z),
        new THREE.Vector3(frameMinX, g.minY, z),
        new THREE.Vector3(frameMinX, g.maxY, z),
      ]);
      const outlineMat = new THREE.LineBasicMaterial({
        color: col,
        transparent: true,
        opacity: 0.34,
      });
      disposableGeoms.push(outlineGeom);
      disposableMats.push(outlineMat);
      scene.add(new THREE.Line(outlineGeom, outlineMat));

      const { sprite, tex, mat } = createPillSprite(
        g.title,
        scaleByParams ? g.paramBadge : undefined,
        g.color,
        0.62,
        false
      );
      disposableTextures.push(tex);
      disposableMats.push(mat);
      sprite.position.set(frameMaxX - sprite.scale.x / 2 - 0.14, g.maxY - 0.34, -0.6);
      scene.add(sprite);
    });

    // =========================================================================
    // 2. LIGHTWEIGHT LAMBERT 3D BLOCKS + ZERO-LAG SINGLE SPRITE LABELS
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
    const addSphereGeom = new THREE.SphereGeometry(0.13, 10, 10);
    disposableGeoms.push(addSphereGeom);
    const invisibleHitMat = new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    disposableMats.push(invisibleHitMat);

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

      let baseOpacity = 0.85;
      if (info.kind === 'io') baseOpacity = 0.24;
      if (info.kind === 'norm') baseOpacity = 0.54;

      const fillMat = new THREE.MeshLambertMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: info.kind === 'add' ? 0.35 : 0.14,
        transparent: true,
        opacity: baseOpacity,
        depthWrite: baseOpacity > 0.55,
      });
      disposableMats.push(fillMat);

      if (info.kind === 'add') {
        grp.add(new THREE.Mesh(addSphereGeom, fillMat));
      } else {
        const geom = new THREE.BoxGeometry(w, h, d);
        const edgeGeom = new THREE.EdgesGeometry(geom);
        const edgeMat = new THREE.LineBasicMaterial({
          color: col,
          transparent: true,
          opacity: info.kind === 'io' ? 0.95 : 0.58,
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
          ? w / 2 + built.sprite.scale.x / 2 + 0.36
          : -(w / 2 + built.sprite.scale.x / 2 + 0.44);

        built.sprite.position.set(labelX, 0, 0);
        built.sprite.userData = { nodeId: info.id };
        pickables.push(built.sprite);
        grp.add(built.sprite);

        const tickStart = isMtp ? w / 2 : -w / 2;
        const tickEnd = isMtp ? tickStart + 0.3 : tickStart - 0.4;
        const tickGeom = new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(tickStart, 0, 0),
          new THREE.Vector3(tickEnd, 0, 0),
        ]);
        const tickMat = new THREE.LineBasicMaterial({
          color: col,
          transparent: true,
          opacity: 0.45,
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

    // =========================================================================
    // 3. EDGES + INSTANCED ARROWHEADS + INSTANCED BRIGHT BACKBONE DATA BALLS
    // =========================================================================
    interface ParticleSpec {
      curve: THREE.Curve<THREE.Vector3>;
      phase: number;
      speed: number;
      scale: number;
      color: THREE.Color;
    }

    const particles: ParticleSpec[] = [];
    const arrowTransforms: { pos: THREE.Vector3; quat: THREE.Quaternion; color: THREE.Color }[] = [];
    const upVec = new THREE.Vector3(0, 1, 0);

    edges.forEach((edge: ChainEdgeInfo, idx: number) => {
      const src = nodeMap.get(edge.from);
      const tgt = nodeMap.get(edge.to);
      if (!src || !tgt) return;

      const pA = new THREE.Vector3(...src.pos);
      const pB = new THREE.Vector3(...tgt.pos);
      let curve: THREE.Curve<THREE.Vector3>;

      if (edge.kind === 'residual') {
        const start = new THREE.Vector3(pA.x + src.size[0] / 2, pA.y, pA.z);
        const end = new THREE.Vector3(pB.x + tgt.size[0] / 2, pB.y, pB.z);
        const outX = edge.arcOutX ?? 1.95;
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
      } else if (Math.abs(pA.x - pB.x) > 0.5) {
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
          ? 0xd6b4fc
          : edge.kind === 'reuse'
          ? 0xe8b866
          : 0x67c1df;

      const pts = curve.getPoints(edge.kind === 'residual' ? 20 : 8);
      const lineGeom = new THREE.BufferGeometry().setFromPoints(pts);
      disposableGeoms.push(lineGeom);

      if (edge.kind === 'reuse') {
        const lineMat = new THREE.LineDashedMaterial({
          color: hex,
          dashSize: 0.16,
          gapSize: 0.11,
          transparent: true,
          opacity: 0.88,
        });
        disposableMats.push(lineMat);
        const lineObj = new THREE.Line(lineGeom, lineMat);
        lineObj.computeLineDistances();
        scene.add(lineObj);
      } else {
        const lineMat = new THREE.LineBasicMaterial({
          color: hex,
          transparent: true,
          opacity: edge.kind === 'residual' ? 0.45 : 0.78,
        });
        disposableMats.push(lineMat);
        scene.add(new THREE.Line(lineGeom, lineMat));
      }

      // Queue arrowhead transform for single InstancedMesh draw call
      const endPt = pts[pts.length - 1];
      const tangent = curve.getTangent(0.985).normalize();
      arrowTransforms.push({
        pos: endPt.clone().addScaledVector(tangent, -0.09),
        quat: new THREE.Quaternion().setFromUnitVectors(upVec, tangent),
        color: new THREE.Color(hex),
      });

      // Main-chain downward data balls: brighter & larger so backbone flow pops unmistakably!
      const isMain = edge.kind === 'data';
      const pColor = new THREE.Color(
        isMain ? 0xbef2ff : edge.kind === 'reuse' ? 0xf5d08a : 0xd6b4fc
      );
      const pScale = isMain ? 1.38 : 0.85;
      const pSpeed = isMain ? 0.58 : 0.34;
      particles.push({
        curve,
        phase: (idx * 0.23) % 1,
        speed: pSpeed,
        scale: pScale,
        color: pColor,
      });
      // Add a 2nd staggered ball on longer main vertical segments so the downward pulse feels continuous
      if (isMain && curve.getLength() > 0.58) {
        particles.push({
          curve,
          phase: ((idx * 0.23) + 0.5) % 1,
          speed: pSpeed,
          scale: pScale,
          color: pColor,
        });
      }
    });

    // Single InstancedMesh for ALL cone arrowheads (1 draw call!)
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

    // Single InstancedMesh for ALL flowing data balls (1 draw call!)
    const dotGeom = new THREE.SphereGeometry(0.068, 8, 8);
    const dotMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    disposableGeoms.push(dotGeom);
    disposableMats.push(dotMat);
    const particleMesh = new THREE.InstancedMesh(dotGeom, dotMat, particles.length);
    particles.forEach((p, i) => particleMesh.setColorAt(i, p.color));
    if (particleMesh.instanceColor) particleMesh.instanceColor.needsUpdate = true;
    scene.add(particleMesh);

    // =========================================================================
    // 4. INTERSECTION OBSERVER (0% GPU WHEN SCROLLED OFF-SCREEN!) & RAYCASTER
    // =========================================================================
    let isVisibleInViewport = true;
    let needsRender = true;
    let animId = 0;

    const io = new IntersectionObserver(
      (entries) => {
        const vis = entries[0]?.isIntersecting ?? true;
        isVisibleInViewport = vis;
        if (vis) {
          needsRender = true;
          startLoop();
        }
      },
      { threshold: 0.02 }
    );
    io.observe(container);

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPt = { x: 0, y: 0 };
    let isUserInteracting = false;

    const getHit = (cx: number, cy: number): string | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((cx - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((cy - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      return hits.length > 0 ? (hits[0].object.userData.nodeId as string) : null;
    };

    const onControlsChange = () => {
      needsRender = true;
      startLoop();
    };
    const onControlsStart = () => {
      isUserInteracting = true;
      needsRender = true;
      startLoop();
    };
    const onControlsEnd = () => {
      isUserInteracting = false;
    };
    controls.addEventListener('change', onControlsChange);
    controls.addEventListener('start', onControlsStart);
    controls.addEventListener('end', onControlsEnd);

    const onDown = (e: PointerEvent) => {
      downPt = { x: e.clientX, y: e.clientY };
    };
    const onUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downPt.x, e.clientY - downPt.y) < 6) {
        const hit = getHit(e.clientX, e.clientY);
        stateRef.current.onSelect(hit);
      }
    };
    let lastHoverCheck = 0;
    const onMove = (e: PointerEvent) => {
      if (isUserInteracting) return;
      // Throttle raycasting on mousemove to ~25Hz to keep low-end CPUs cool
      const now = performance.now();
      if (now - lastHoverCheck < 40) return;
      lastHoverCheck = now;
      const hit = getHit(e.clientX, e.clientY);
      setHoveredId((prev) => (prev === hit ? prev : hit));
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
      needsRender = true;
      startLoop();
    });
    resizeObserver.observe(container);

    // =========================================================================
    // 5. ZERO-ALLOCATION, VIEWPORT-AWARE RENDER LOOP
    // =========================================================================
    const clock = new THREE.Clock();
    let playT = 0;
    let lastReset = resetRef.current;
    let resetting = false;
    let idleFrames = 0;

    const pPos = new THREE.Vector3();
    const pScaleVec = new THREE.Vector3();
    const idQuat = new THREE.Quaternion();
    const pMat4 = new THREE.Matrix4();

    const step = () => {
      animId = 0;
      if (!isVisibleInViewport) return;

      const dt = Math.min(clock.getDelta(), 0.05);
      const { selectedId: sel, hoveredId: hov, isPlaying: playing } = stateRef.current;

      if (resetRef.current !== lastReset) {
        lastReset = resetRef.current;
        resetting = true;
      }
      if (resetting) {
        camera.position.lerp(DEFAULT_CAM, 0.14);
        controls.target.lerp(DEFAULT_TARGET, 0.14);
        needsRender = true;
        if (camera.position.distanceTo(DEFAULT_CAM) < 0.08) resetting = false;
      }

      if (playing) {
        playT += dt;
        needsRender = true;
      }

      // Update node highlight state
      nodeVisMap.forEach((nv, id) => {
        const isSel = id === sel;
        const isHov = id === hov;
        const targetEmissive = isSel ? 0.52 : isHov ? 0.34 : nv.info.kind === 'add' ? 0.32 : 0.14;
        if (Math.abs(nv.fillMat.emissiveIntensity - targetEmissive) > 0.005) {
          nv.fillMat.emissiveIntensity = THREE.MathUtils.lerp(
            nv.fillMat.emissiveIntensity,
            targetEmissive,
            0.2
          );
          needsRender = true;
        }
        const targetHalo = isSel ? 0.92 : 0;
        if (Math.abs(nv.haloMat.opacity - targetHalo) > 0.005) {
          nv.haloMat.opacity = THREE.MathUtils.lerp(nv.haloMat.opacity, targetHalo, 0.22);
          needsRender = true;
        }
        if (nv.sprite && nv.baseSpriteScale) {
          const mul = isSel ? 1.12 : isHov ? 1.06 : 1.0;
          const tx = nv.baseSpriteScale.x * mul;
          if (Math.abs(nv.sprite.scale.x - tx) > 0.005) {
            nv.sprite.scale.set(
              THREE.MathUtils.lerp(nv.sprite.scale.x, tx, 0.22),
              THREE.MathUtils.lerp(nv.sprite.scale.y, nv.baseSpriteScale.y * mul, 0.22),
              1
            );
            needsRender = true;
          }
        }
      });

      // Update ALL flowing data balls in a single InstancedMesh buffer
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const t = (p.phase + playT * p.speed) % 1;
        p.curve.getPointAt(t, pPos);
        // Smooth fade-in/out near endpoints via scale envelope
        const env = Math.sin(t * Math.PI);
        const s = p.scale * (0.35 + 0.65 * env);
        pScaleVec.set(s, s, s);
        pMat4.compose(pPos, idQuat, pScaleVec);
        particleMesh.setMatrixAt(i, pMat4);
      }
      particleMesh.instanceMatrix.needsUpdate = true;

      controls.update();
      renderer.render(scene, camera);

      if (playing || resetting || isUserInteracting || needsRender) {
        idleFrames = playing || resetting || isUserInteracting ? 0 : idleFrames + 1;
        needsRender = false;
        // Let damping settle for ~20 frames after pause/drag before sleeping GPU
        if (idleFrames < 24) {
          animId = requestAnimationFrame(step);
        }
      }
    };

    function startLoop() {
      if (!animId && isVisibleInViewport) {
        clock.getDelta();
        idleFrames = 0;
        animId = requestAnimationFrame(step);
      }
    }

    wakeLoopRef.current = () => {
      needsRender = true;
      startLoop();
    };

    startLoop();

    return () => {
      if (animId) cancelAnimationFrame(animId);
      io.disconnect();
      resizeObserver.disconnect();
      controls.removeEventListener('change', onControlsChange);
      controls.removeEventListener('start', onControlsStart);
      controls.removeEventListener('end', onControlsEnd);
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
  }, [chainData, scaleByParams]);

  if (webglError) {
    return (
      <div className="h-[600px] flex items-center justify-center text-[13px] text-[#9399A2]">
        当前浏览器暂不支持 WebGL 3D 渲染。
      </div>
    );
  }

  return (
    <div className="relative w-full h-[580px] sm:h-[640px] overflow-hidden select-none bg-[#08090D]">
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(ellipse at 50% 48%, rgba(82, 199, 154, 0.045) 0%, rgba(126, 168, 232, 0.035) 45%, rgba(8, 9, 13, 0) 75%)',
        }}
      />
      <div ref={containerRef} className="w-full h-full" />
    </div>
  );
}
