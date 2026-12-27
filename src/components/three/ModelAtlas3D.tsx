import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type {
  EdgeKind,
  ExpandLevel,
  GraphEdge,
  GraphNode,
  ModelAtlasSpec,
} from '../../core/modelGraph';

export type LabelDisplayMode = 'smart' | 'all';
export type CameraPreset = 'iso' | 'front';

interface ModelAtlas3DProps {
  spec: ModelAtlasSpec;
  level: ExpandLevel;
  selectedId: string;
  onSelectNode: (id: string) => void;
  onChangeLevel: (level: ExpandLevel) => void;
  traceMode: boolean;
  labelMode: LabelDisplayMode;
  cameraPreset: CameraPreset;
  isPlaying: boolean;
  resetSignal: number;
}

const EDGE_COLORS: Record<EdgeKind, number> = {
  data: 0x67c1df,
  residual: 0xd98be8,
  reuse: 0xdfb06e,
  feedback: 0x34d399,
};

function getNodePos(node: GraphNode, level: ExpandLevel): THREE.Vector3 {
  const p = node.pos[level] ?? Object.values(node.pos)[0] ?? [0, 0, 0];
  return new THREE.Vector3(p[0], p[1], p[2]);
}

function buildRoundedRectPoints(
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
  z: number,
  r = 0.28
): THREE.Vector3[] {
  const radius = Math.min(r, (maxX - minX) / 2, (maxY - minY) / 2);
  const pts: THREE.Vector3[] = [];
  const corners: [number, number, number][] = [
    [maxX - radius, maxY - radius, 0],
    [minX + radius, maxY - radius, Math.PI / 2],
    [minX + radius, minY + radius, Math.PI],
    [maxX - radius, minY + radius, Math.PI * 1.5],
  ];
  for (const [cx, cy, start] of corners) {
    for (let s = 0; s <= 5; s++) {
      const a = start + (s / 5) * (Math.PI / 2);
      pts.push(new THREE.Vector3(cx + Math.cos(a) * radius, cy + Math.sin(a) * radius, z));
    }
  }
  pts.push(pts[0].clone());
  return pts;
}

function computeEdgeCurve(
  edge: GraphEdge,
  src: GraphNode,
  tgt: GraphNode,
  level: ExpandLevel
): THREE.Curve<THREE.Vector3> {
  const pA = getNodePos(src, level);
  const pB = getNodePos(tgt, level);

  // Self-loop feedback (e.g. DeltaNet S_{t-1} -> S_t)
  if (src.id === tgt.id) {
    const [dx, dy, dz] = edge.curveOffset ?? [1.3, 0.35, 0.3];
    const start = new THREE.Vector3(pA.x + src.size[0] / 2, pA.y - 0.14, pA.z);
    const end = new THREE.Vector3(pA.x + src.size[0] / 2, pA.y + 0.16, pA.z);
    const c1 = new THREE.Vector3(pA.x + src.size[0] / 2 + dx, pA.y - dy - 0.35, pA.z + dz);
    const c2 = new THREE.Vector3(pA.x + src.size[0] / 2 + dx, pA.y + dy + 0.35, pA.z + dz);
    return new THREE.CubicBezierCurve3(start, c1, c2, end);
  }

  const sameRow = Math.abs(pA.y - pB.y) < 0.25;
  let start: THREE.Vector3;
  let end: THREE.Vector3;

  if (sameRow) {
    // Horizontal connection (e.g., GDN -> (+) -> MoE, or MTP -> LM Head)
    const dir = pB.x >= pA.x ? 1 : -1;
    start = new THREE.Vector3(pA.x + dir * (src.size[0] / 2), pA.y, pA.z);
    end = new THREE.Vector3(pB.x - dir * (tgt.size[0] / 2), pB.y, pB.z);
  } else {
    // Standard Top-to-Bottom connection (bottom port of src -> top port of tgt)
    const goingDown = pB.y < pA.y;
    const dirY = goingDown ? -1 : 1;
    start = new THREE.Vector3(pA.x, pA.y + dirY * (src.size[1] / 2), pA.z);
    end = new THREE.Vector3(pB.x, pB.y - dirY * (tgt.size[1] / 2), pB.z);
  }

  const mid = start.clone().lerp(end, 0.5);
  if (edge.curveOffset) {
    mid.x += edge.curveOffset[0];
    mid.y += edge.curveOffset[1];
    mid.z += edge.curveOffset[2];
    return new THREE.QuadraticBezierCurve3(start, mid, end);
  }

  // Smooth S-curve for vertical step transitions
  if (!sameRow && Math.abs(pA.x - pB.x) > 0.2) {
    const c1 = new THREE.Vector3(start.x, mid.y, start.z);
    const c2 = new THREE.Vector3(end.x, mid.y, end.z);
    return new THREE.CubicBezierCurve3(start, c1, c2, end);
  }

  return new THREE.QuadraticBezierCurve3(start, mid, end);
}

export default function ModelAtlas3D({
  spec,
  level,
  selectedId,
  onSelectNode,
  onChangeLevel,
  traceMode,
  labelMode,
  cameraPreset,
  isPlaying,
  resetSignal,
}: ModelAtlas3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const labelElsRef = useRef<Record<string, HTMLButtonElement | null>>({});
  const frameElsRef = useRef<Record<string, HTMLDivElement | null>>({});
  const opElsRef = useRef<Record<string, HTMLDivElement | null>>({});
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [webglError, setWebglError] = useState(false);

  // Compute visible subgraph for current hierarchy level
  const visibleNodes = useMemo(
    () => spec.nodes.filter((n) => n.levels.includes(level)),
    [spec.nodes, level]
  );

  const visibleNodeMap = useMemo(() => {
    const m = new Map<string, GraphNode>();
    visibleNodes.forEach((n) => m.set(n.id, n));
    return m;
  }, [visibleNodes]);

  const visibleEdges = useMemo(
    () =>
      spec.edges.filter(
        (e) =>
          e.levels.includes(level) &&
          visibleNodeMap.has(e.source) &&
          visibleNodeMap.has(e.target)
      ),
    [spec.edges, level, visibleNodeMap]
  );

  const visibleGroups = useMemo(
    () => spec.groups.filter((g) => g.levels.includes(level)),
    [spec.groups, level]
  );

  // Direct trace focus set (selected node + direct incoming/outgoing neighbors)
  const focusSet = useMemo(() => {
    if (!traceMode || !visibleNodeMap.has(selectedId)) return null;
    const set = new Set<string>([selectedId]);
    visibleEdges.forEach((e) => {
      if (e.source === selectedId) set.add(e.target);
      if (e.target === selectedId) set.add(e.source);
    });
    return set;
  }, [traceMode, selectedId, visibleEdges, visibleNodeMap]);

  // Keep reactive refs for Three.js loop
  const propsRef = useRef({
    selectedId,
    hoveredId,
    focusSet,
    isPlaying,
    cameraPreset,
    onSelectNode,
    onChangeLevel,
  });
  propsRef.current = {
    selectedId,
    hoveredId,
    focusSet,
    isPlaying,
    cameraPreset,
    onSelectNode,
    onChangeLevel,
  };

  const resetCamTriggerRef = useRef(0);
  useEffect(() => {
    resetCamTriggerRef.current = resetSignal;
  }, [resetSignal]);

  // Rebuild clean Three.js scene when level changes (fast, <5ms)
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

    // Compute exact bounding box of visible nodes for perfect auto-framing!
    const bounds = new THREE.Box3();
    visibleNodes.forEach((n) => {
      const p = getNodePos(n, level);
      const half = new THREE.Vector3(n.size[0] / 2, n.size[1] / 2, n.size[2] / 2);
      bounds.expandByPoint(p.clone().add(half));
      bounds.expandByPoint(p.clone().sub(half));
    });
    const center = bounds.getCenter(new THREE.Vector3());
    const size = bounds.getSize(new THREE.Vector3());
    const maxSpan = Math.max(size.x * 1.05, size.y * 1.18, 6.5);

    const camera = new THREE.PerspectiveCamera(
      34,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.1,
      140
    );

    const dist = maxSpan * 1.52;
    const getPresetPos = (preset: CameraPreset) =>
      preset === 'front'
        ? new THREE.Vector3(center.x, center.y, center.z + dist * 1.06)
        : new THREE.Vector3(
            center.x + dist * 0.28,
            center.y + dist * 0.14,
            center.z + dist * 0.98
          );

    camera.position.copy(getPresetPos(propsRef.current.cameraPreset));

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.copy(center);
    controls.minDistance = 5;
    controls.maxDistance = 36;
    controls.maxPolarAngle = Math.PI * 0.82;
    controls.minPolarAngle = Math.PI * 0.12;

    // Lighting — crisp Linear dark studio + warm rim
    scene.add(new THREE.AmbientLight(0xdce4f0, 0.88));
    const keyLight = new THREE.DirectionalLight(0xf4f1ea, 1.35);
    keyLight.position.set(8, 14, 14);
    scene.add(keyLight);
    const rimLight = new THREE.PointLight(0xd97757, 1.5, 34);
    rimLight.position.set(-10, -4, 8);
    scene.add(rimLight);
    const fillLight = new THREE.PointLight(0x6b9bd2, 1.4, 34);
    fillLight.position.set(10, 4, 8);
    scene.add(fillLight);

    // Subtle engineering coordinate grid plane behind graph
    const bgGrid = new THREE.GridHelper(24, 24, 0x1e2532, 0x12161e);
    bgGrid.rotation.x = Math.PI / 2;
    bgGrid.position.set(center.x, center.y, -1.8);
    const gridMats = Array.isArray(bgGrid.material) ? bgGrid.material : [bgGrid.material];
    gridMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.34;
    });
    scene.add(bgGrid);

    // =========================================================================
    // 1. TRANSLUCENT 3D GROUP FRAMES (Model-Atlas GroupFrames.tsx style!)
    // =========================================================================
    const frameAnchors: Record<string, THREE.Vector3> = {};
    const frameVisuals: { mat: THREE.MeshBasicMaterial; lineMat: THREE.LineBasicMaterial }[] = [];

    visibleGroups.forEach((grp) => {
      const members = visibleNodes.filter((n) => n.groupId === grp.id);
      if (members.length === 0) return;

      const gBox = new THREE.Box3();
      members.forEach((m) => {
        const p = getNodePos(m, level);
        gBox.expandByPoint(
          new THREE.Vector3(p.x - m.size[0] / 2, p.y - m.size[1] / 2, p.z)
        );
        gBox.expandByPoint(
          new THREE.Vector3(p.x + m.size[0] / 2, p.y + m.size[1] / 2, p.z)
        );
      });

      const [padX, padY] = grp.padding ?? [0.5, 0.45];
      const minX = gBox.min.x - padX;
      const maxX = gBox.max.x + padX;
      const minY = gBox.min.y - padY;
      const maxY = gBox.max.y + padY;
      const z = grp.zOffset ?? -0.35;
      const color = new THREE.Color(grp.color);

      const plane = new THREE.Mesh(
        new THREE.PlaneGeometry(maxX - minX, maxY - minY),
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.055,
          depthWrite: false,
        })
      );
      plane.position.set((minX + maxX) / 2, (minY + maxY) / 2, z - 0.02);
      scene.add(plane);

      const outlinePts = buildRoundedRectPoints(minX, minY, maxX, maxY, z, 0.25);
      const outlineGeom = new THREE.BufferGeometry().setFromPoints(outlinePts);
      const outlineMat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: 0.58,
      });
      scene.add(new THREE.Line(outlineGeom, outlineMat));

      frameVisuals.push({
        mat: plane.material as THREE.MeshBasicMaterial,
        lineMat: outlineMat,
      });
      frameAnchors[grp.id] = new THREE.Vector3(minX + 0.12, maxY + 0.06, z);
    });

    // =========================================================================
    // 2. DISTINCT LAYER GLYPHS (io / thin / slab / op / group)
    // =========================================================================
    interface NodeVisual {
      node: GraphNode;
      group: THREE.Group;
      fillMat: THREE.MeshStandardMaterial;
      edgeMat: THREE.LineBasicMaterial;
      haloMesh: THREE.LineSegments;
      baseFillOpacity: number;
      baseEdgeOpacity: number;
    }

    const pickables: THREE.Object3D[] = [];
    const nodeVisuals = new Map<string, NodeVisual>();

    visibleNodes.forEach((node) => {
      const grp = new THREE.Group();
      const pos = getNodePos(node, level);
      grp.position.copy(pos);
      const [w, h, d] = node.size;
      const col = new THREE.Color(node.color);

      // Invisible generous hit-box so thin wafers & op spheres are effortless to click
      const hitMesh = new THREE.Mesh(
        new THREE.BoxGeometry(Math.max(w, 0.6) + 0.14, Math.max(h, 0.45) + 0.14, Math.max(d, 0.5) + 0.14),
        new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })
      );
      hitMesh.userData = { nodeId: node.id };
      grp.add(hitMesh);
      pickables.push(hitMesh);

      let geom: THREE.BufferGeometry;
      let baseFillOpacity = 0.72;
      let baseEdgeOpacity = 0.85;

      if (node.kind === 'op') {
        geom = new THREE.IcosahedronGeometry(Math.max(w, 0.36) * 0.56, 1);
        baseFillOpacity = 0.9;
        baseEdgeOpacity = 0.6;
      } else {
        geom = new THREE.BoxGeometry(w, h, d);
        if (node.kind === 'io') {
          baseFillOpacity = 0.18;
          baseEdgeOpacity = 0.95;
        } else if (node.kind === 'thin') {
          baseFillOpacity = 0.45;
          baseEdgeOpacity = 0.88;
        } else if (node.kind === 'group') {
          baseFillOpacity = 0.56;
          baseEdgeOpacity = 0.92;
        } else {
          // slab
          baseFillOpacity = 0.74;
          baseEdgeOpacity = 0.78;
        }
      }

      const fillMat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: node.kind === 'op' ? 0.35 : 0.14,
        transparent: true,
        opacity: baseFillOpacity,
        roughness: node.kind === 'thin' ? 0.22 : 0.4,
        metalness: 0.14,
        depthWrite: baseFillOpacity > 0.6,
      });
      const mainMesh = new THREE.Mesh(geom, fillMat);
      grp.add(mainMesh);

      const edgeMat = new THREE.LineBasicMaterial({
        color: col,
        transparent: true,
        opacity: baseEdgeOpacity,
      });
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geom), edgeMat);
      grp.add(edges);

      // Extra visual signature details per glyph type (model-atlas style!)
      if (node.kind === 'io') {
        // Internal tensor channel slices
        for (let s = -1; s <= 1; s++) {
          const slice = new THREE.Mesh(
            new THREE.BoxGeometry(0.015, h * 0.88, d * 0.88),
            new THREE.MeshBasicMaterial({
              color: col,
              transparent: true,
              opacity: 0.25,
              depthWrite: false,
            })
          );
          slice.position.x = s * (w * 0.24);
          grp.add(slice);
        }
      } else if (node.kind === 'group') {
        // Double-stacked inner plate hint showing this block contains nested layers
        const inner = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(w * 0.92, h * 0.76, d * 0.86)),
          new THREE.LineBasicMaterial({
            color: 0xf4f1ea,
            transparent: true,
            opacity: 0.25,
          })
        );
        grp.add(inner);
      } else if (node.kind === 'slab') {
        // Left vertical accent stripe on front face
        const stripe = new THREE.Mesh(
          new THREE.BoxGeometry(0.045, h * 0.72, 0.015),
          new THREE.MeshBasicMaterial({ color: 0xf4f1ea, transparent: true, opacity: 0.6 })
        );
        stripe.position.set(-w / 2 + 0.09, 0, d / 2 + 0.01);
        grp.add(stripe);
      }

      // Crisp selection bounding halo (visible when selected)
      const haloMat = new THREE.LineBasicMaterial({
        color: 0xf4f1ea,
        transparent: true,
        opacity: 0,
      });
      const haloMesh = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 0.18, h + 0.18, d + 0.18)),
        haloMat
      );
      grp.add(haloMesh);

      scene.add(grp);
      nodeVisuals.set(node.id, {
        node,
        group: grp,
        fillMat,
        edgeMat,
        haloMesh,
        baseFillOpacity,
        baseEdgeOpacity,
      });
    });

    // =========================================================================
    // 3. DIRECTED FLOW EDGES + 3D CONE ARROWHEADS + FLOWING PARTICLES
    // =========================================================================
    interface EdgeVisual {
      edge: GraphEdge;
      curve: THREE.Curve<THREE.Vector3>;
      lineMat: THREE.LineBasicMaterial | THREE.LineDashedMaterial;
      coneMat: THREE.MeshBasicMaterial;
      particle: THREE.Mesh;
      particleMat: THREE.MeshBasicMaterial;
      phaseOffset: number;
    }

    const edgeVisuals: EdgeVisual[] = [];
    const coneGeom = new THREE.ConeGeometry(0.075, 0.2, 10);
    const dotGeom = new THREE.SphereGeometry(0.048, 8, 8);
    const upVec = new THREE.Vector3(0, 1, 0);

    visibleEdges.forEach((edge, idx) => {
      const src = visibleNodeMap.get(edge.source);
      const tgt = visibleNodeMap.get(edge.target);
      if (!src || !tgt) return;

      const curve = computeEdgeCurve(edge, src, tgt, level);
      const pts = curve.getPoints(32);
      const lineGeom = new THREE.BufferGeometry().setFromPoints(pts);
      const hex = EDGE_COLORS[edge.kind];
      const dashed = edge.kind === 'reuse' || edge.kind === 'feedback';

      let lineMat: THREE.LineBasicMaterial | THREE.LineDashedMaterial;
      let lineObj: THREE.Line;
      if (dashed) {
        lineMat = new THREE.LineDashedMaterial({
          color: hex,
          dashSize: 0.18,
          gapSize: 0.12,
          transparent: true,
          opacity: 0.82,
        });
        lineObj = new THREE.Line(lineGeom, lineMat);
        lineObj.computeLineDistances();
      } else {
        lineMat = new THREE.LineBasicMaterial({
          color: hex,
          transparent: true,
          opacity: edge.kind === 'residual' ? 0.65 : 0.72,
        });
        lineObj = new THREE.Line(lineGeom, lineMat);
      }
      scene.add(lineObj);

      // 3D Cone Arrowhead oriented cleanly along end tangent!
      const endPt = pts[pts.length - 1];
      const tangent = curve.getTangent(0.985).normalize();
      const quat = new THREE.Quaternion().setFromUnitVectors(upVec, tangent);
      const coneMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity: 0.9,
      });
      const cone = new THREE.Mesh(coneGeom, coneMat);
      cone.position.copy(endPt).addScaledVector(tangent, -0.09);
      cone.quaternion.copy(quat);
      scene.add(cone);

      // Flowing data particle riding directly along this edge
      const pMat = new THREE.MeshBasicMaterial({
        color: hex,
        transparent: true,
        opacity: 0.95,
      });
      const particle = new THREE.Mesh(dotGeom, pMat);
      scene.add(particle);

      edgeVisuals.push({
        edge,
        curve,
        lineMat,
        coneMat,
        particle,
        particleMat: pMat,
        phaseOffset: (idx * 0.27) % 1,
      });
    });

    // =========================================================================
    // 4. RAYCASTER CLICK, DOUBLE-CLICK & HOVER
    // =========================================================================
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downPt = { x: 0, y: 0 };

    const hitNodeId = (cx: number, cy: number): string | null => {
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
        const id = hitNodeId(e.clientX, e.clientY);
        if (id) propsRef.current.onSelectNode(id);
      }
    };
    const onDblClick = (e: MouseEvent) => {
      const id = hitNodeId(e.clientX, e.clientY);
      if (!id) return;
      const node = visibleNodeMap.get(id);
      if (node?.doubleClickLevel) {
        propsRef.current.onChangeLevel(node.doubleClickLevel);
      }
    };
    const onMove = (e: PointerEvent) => {
      const id = hitNodeId(e.clientX, e.clientY);
      setHoveredId(id);
      renderer.domElement.style.cursor = id ? 'pointer' : 'grab';
    };

    renderer.domElement.addEventListener('pointerdown', onDown);
    renderer.domElement.addEventListener('pointerup', onUp);
    renderer.domElement.addEventListener('dblclick', onDblClick);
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
    // 5. ANIMATION, TRACE DIMMING & 3D→2D LABEL PROJECTION LOOP
    // =========================================================================
    const clock = new THREE.Clock();
    let playT = 0;
    let animId = 0;
    let lastPreset = propsRef.current.cameraPreset;
    let lastReset = resetCamTriggerRef.current;
    let camLerpTarget: THREE.Vector3 | null = null;
    const proj = new THREE.Vector3();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const dt = Math.min(clock.getDelta(), 0.05);
      const {
        selectedId: sel,
        hoveredId: hov,
        focusSet: focus,
        isPlaying: playing,
        cameraPreset: preset,
      } = propsRef.current;

      if (playing) playT += dt;

      // Smoothly transition camera if preset or reset signal changed
      if (preset !== lastPreset || resetCamTriggerRef.current !== lastReset) {
        lastPreset = preset;
        lastReset = resetCamTriggerRef.current;
        camLerpTarget = getPresetPos(preset);
      }
      if (camLerpTarget) {
        camera.position.lerp(camLerpTarget, 0.12);
        controls.target.lerp(center, 0.12);
        if (camera.position.distanceTo(camLerpTarget) < 0.06) {
          camLerpTarget = null;
        }
      }

      // Dim or highlight group frames under Trace mode
      frameVisuals.forEach((fv) => {
        fv.lineMat.opacity = THREE.MathUtils.lerp(
          fv.lineMat.opacity,
          focus ? 0.24 : 0.58,
          0.12
        );
      });

      // Update node visual emphasis & Trace dimming
      nodeVisuals.forEach((nv, id) => {
        const isSel = id === sel;
        const isHov = id === hov;
        const muted = focus !== null && !focus.has(id);
        const mult = muted ? 0.18 : 1;

        nv.fillMat.opacity = THREE.MathUtils.lerp(
          nv.fillMat.opacity,
          nv.baseFillOpacity * mult,
          0.14
        );
        nv.fillMat.emissiveIntensity = THREE.MathUtils.lerp(
          nv.fillMat.emissiveIntensity,
          muted ? 0.02 : isSel ? 0.55 : isHov ? 0.36 : nv.node.kind === 'op' ? 0.32 : 0.14,
          0.14
        );
        nv.edgeMat.opacity = THREE.MathUtils.lerp(
          nv.edgeMat.opacity,
          (isSel || isHov ? 1 : nv.baseEdgeOpacity) * mult,
          0.14
        );
        const haloMat = nv.haloMesh.material as THREE.LineBasicMaterial;
        haloMat.opacity = THREE.MathUtils.lerp(haloMat.opacity, isSel ? 0.92 : 0, 0.16);
      });

      // Update directed edge emphasis & particles riding along curves
      edgeVisuals.forEach((ev) => {
        const directTouch =
          ev.edge.source === sel || ev.edge.target === sel;
        const muted = focus !== null && !directTouch;
        const targetOp = muted ? 0.09 : directTouch ? 1.0 : 0.65;

        ev.lineMat.opacity = THREE.MathUtils.lerp(ev.lineMat.opacity, targetOp, 0.14);
        ev.coneMat.opacity = THREE.MathUtils.lerp(
          ev.coneMat.opacity,
          muted ? 0.1 : 0.95,
          0.14
        );

        const speed = ev.edge.kind === 'feedback' ? 0.45 : 0.34;
        const t = (ev.phaseOffset + playT * speed) % 1;
        ev.curve.getPointAt(t, ev.particle.position);
        ev.particleMat.opacity = muted ? 0 : Math.sin(t * Math.PI) * 0.95;
      });

      controls.update();
      renderer.render(scene, camera);

      // Project crisp HTML overlays (Node Labels, Op Symbols, Group Frame Titles)
      const w = container.clientWidth;
      const h = container.clientHeight;

      visibleNodes.forEach((node) => {
        const pos = getNodePos(node, level);
        // Operator symbol directly on sphere center (+, ⊙, ⊕)
        const opEl = opElsRef.current[node.id];
        if (opEl) {
          proj.set(pos.x, pos.y, pos.z + 0.24).project(camera);
          const sx = (proj.x * 0.5 + 0.5) * w;
          const sy = (-proj.y * 0.5 + 0.5) * h;
          opEl.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -50%)`;
        }

        // Node label pill placed neatly just above/on the node
        const lblEl = labelElsRef.current[node.id];
        if (lblEl) {
          const offsetY = node.kind === 'op' ? node.size[1] * 0.85 : 0;
          proj.set(pos.x, pos.y + offsetY, pos.z + node.size[2] / 2 + 0.05).project(camera);
          if (proj.z > 1) {
            lblEl.style.visibility = 'hidden';
          } else {
            lblEl.style.visibility = 'visible';
            const sx = (proj.x * 0.5 + 0.5) * w;
            const sy = (-proj.y * 0.5 + 0.5) * h;
            lblEl.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -50%)`;
          }
        }
      });

      visibleGroups.forEach((grp) => {
        const el = frameElsRef.current[grp.id];
        const anchor = frameAnchors[grp.id];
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
      renderer.domElement.removeEventListener('dblclick', onDblClick);
      renderer.domElement.removeEventListener('pointermove', onMove);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [level, visibleNodes, visibleEdges, visibleGroups, visibleNodeMap]);

  if (webglError) {
    return (
      <div className="h-[560px] flex items-center justify-center text-[13px] text-[#9399A2]">
        当前浏览器环境暂不支持 WebGL 3D 渲染。
      </div>
    );
  }

  return (
    <div className="relative w-full h-[540px] sm:h-[600px] overflow-hidden select-none bg-[#08090C]">
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(circle at 50% 45%, rgba(107, 155, 210, 0.06) 0%, rgba(108, 184, 148, 0.04) 42%, rgba(8, 9, 12, 0) 75%)',
        }}
      />

      <div ref={containerRef} className="w-full h-full" />

      {/* 3D-Projected Labels, Group Frame Headers & Operator Symbols */}
      <div className="absolute inset-0 pointer-events-none overflow-hidden">
        {/* Group Frame Header Badges */}
        {visibleGroups.map((grp) => (
          <div
            key={grp.id}
            ref={(el) => {
              frameElsRef.current[grp.id] = el;
            }}
            className={`absolute top-0 left-0 px-2 py-0.5 rounded-md bg-[#0A0D12]/90 border text-[10px] font-mono whitespace-nowrap transition-opacity ${
              focusSet ? 'opacity-45' : 'opacity-95'
            }`}
            style={{ borderColor: `${grp.color}66`, color: grp.color }}
          >
            <span className="font-semibold">{grp.title}</span>
            <span className="text-[#9399A2] ml-1.5 hidden sm:inline">
              {grp.subtitle}
            </span>
          </div>
        ))}

        {/* Operator Symbols (+, ⊙, ⊕) directly over spheres */}
        {visibleNodes
          .filter((n) => n.kind === 'op' && n.opSymbol)
          .map((n) => {
            const muted = focusSet !== null && !focusSet.has(n.id);
            return (
              <div
                key={`sym-${n.id}`}
                ref={(el) => {
                  opElsRef.current[n.id] = el;
                }}
                className={`absolute top-0 left-0 font-mono text-[12px] font-bold text-[#08090A] transition-opacity ${
                  muted ? 'opacity-20' : 'opacity-100'
                }`}
              >
                {n.opSymbol}
              </div>
            );
          })}

        {/* Node Surface / Card Labels */}
        {visibleNodes.map((n) => {
          const isSel = n.id === selectedId;
          const isHov = n.id === hoveredId;
          const muted = focusSet !== null && !focusSet.has(n.id);

          // In 'smart' mode: hide op labels unless active, show clean surface labels on slabs/groups/io
          const show =
            n.kind === 'op'
              ? isSel || isHov
              : labelMode === 'all' ||
                isSel ||
                isHov ||
                !muted;

          if (!show) return null;

          return (
            <button
              key={`lbl-${n.id}`}
              ref={(el) => {
                labelElsRef.current[n.id] = el;
              }}
              type="button"
              onClick={() => onSelectNode(n.id)}
              onDoubleClick={() => {
                if (n.doubleClickLevel) onChangeLevel(n.doubleClickLevel);
              }}
              className={`pointer-events-auto absolute top-0 left-0 px-2 py-0.5 rounded backdrop-blur-sm border text-center transition-all cursor-pointer ${
                isSel
                  ? 'bg-[#0D1118]/95 border-white/55 shadow-[0_4px_18px_rgba(0,0,0,0.85)] z-30 scale-[1.03]'
                  : muted
                  ? 'bg-[#08090C]/60 border-white/[0.06] opacity-20 z-10'
                  : 'bg-[#090B10]/82 border-white/[0.14] hover:border-white/35 z-20'
              }`}
            >
              <div className="text-[10px] font-medium text-[#F4F1EA] whitespace-nowrap leading-tight">
                {n.shortLabel ?? n.name}
              </div>
              {(isSel || isHov || labelMode === 'all' || n.kind === 'io' || n.kind === 'group') && (
                <div
                  className="font-mono text-[9px] whitespace-nowrap leading-tight mt-0.5"
                  style={{ color: isSel ? n.color : '#9399A2' }}
                >
                  {n.outShape}
                </div>
              )}
            </button>
          );
        })}
      </div>

      {/* Bottom Edge Semantics Legend */}
      <div className="absolute bottom-3 left-3.5 right-3.5 pointer-events-none flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-3 px-2.5 py-1 rounded-md bg-[#08090A]/85 border border-white/[0.07] font-mono text-[9.5px] text-[#9399A2]">
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-[#67C1DF]" />
            主数据流 (Top → Down)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-[#D98BE8]" />
            残差跳连
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 border-t border-dashed border-[#DFB06E]" />
            权重复用 (Shared LM Head)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-3 border-t border-dashed border-[#34D399]" />
            O(1) 状态递推
          </span>
        </div>

        <span className="hidden sm:inline font-mono text-[9.5px] text-[#5E6570] px-2 py-1 rounded bg-[#08090A]/80">
          单击选中 · 双击块展开/折叠 · 拖拽旋转
        </span>
      </div>
    </div>
  );
}
