import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { QwenModuleId } from '../../data/qwen35Modules';

interface Qwen35CanvasProps {
  selectedModule: QwenModuleId;
  onSelectModule: (id: QwenModuleId) => void;
  exploded: boolean;
  contextMode: '16K' | '1M';
  isPlaying: boolean;
  resetSignal: number;
}

const MODULE_LABELS: Record<QwenModuleId, string> = {
  'input-norm': 'Zero-Centered RMSNorm',
  'gdn-stack': '3× Gated DeltaNet (O(1) State)',
  'gated-attn': '1× Gated Full Attention (KV Slab)',
  'moe-grid': 'High-Sparsity MoE (4.3% Active)',
  'mtp-head': 'MTP Speculative Head',
};

function createBlueprintBox(
  w: number,
  h: number,
  d: number,
  fillColor: number,
  edgeColor: number,
  fillOpacity: number,
  edgeOpacity: number,
  moduleId: QwenModuleId
) {
  const group = new THREE.Group();
  const geom = new THREE.BoxGeometry(w, h, d);
  const mat = new THREE.MeshPhysicalMaterial({
    color: fillColor,
    transparent: true,
    opacity: fillOpacity,
    roughness: 0.35,
    metalness: 0.2,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.userData = { moduleId, baseOpacity: fillOpacity };

  const edgesGeom = new THREE.EdgesGeometry(geom);
  const edgesMat = new THREE.LineBasicMaterial({
    color: edgeColor,
    transparent: true,
    opacity: edgeOpacity,
  });
  const wireframe = new THREE.LineSegments(edgesGeom, edgesMat);
  wireframe.userData = { moduleId, baseEdgeOpacity: edgeOpacity };

  group.add(mesh);
  group.add(wireframe);
  return { group, mesh, wireframe, mat, edgesMat };
}

export default function Qwen35Canvas({
  selectedModule,
  onSelectModule,
  exploded,
  contextMode,
  isPlaying,
  resetSignal,
}: Qwen35CanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [hoveredModule, setHoveredModule] = useState<QwenModuleId | null>(null);
  const [webglError, setWebglError] = useState(false);

  // Refs for mutable animation props so the WebGL loop never restarts on UI state toggles
  const stateRef = useRef({
    selectedModule,
    exploded,
    contextMode,
    isPlaying,
    onSelectModule,
  });
  stateRef.current = {
    selectedModule,
    exploded,
    contextMode,
    isPlaying,
    onSelectModule,
  };

  const resetCameraFnRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (resetSignal > 0 && resetCameraFnRef.current) {
      resetCameraFnRef.current();
    }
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

    const camera = new THREE.PerspectiveCamera(
      36,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.1,
      100
    );
    const DEFAULT_CAM_POS = new THREE.Vector3(9.6, 5.8, 11.4);
    const DEFAULT_TARGET = new THREE.Vector3(0.55, 0.2, 0);
    camera.position.copy(DEFAULT_CAM_POS);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.enablePan = false;
    controls.minDistance = 5.8;
    controls.maxDistance = 19;
    controls.maxPolarAngle = Math.PI * 0.56;
    controls.minPolarAngle = Math.PI * 0.14;
    controls.target.copy(DEFAULT_TARGET);
    controls.autoRotate = true;
    controls.autoRotateSpeed = 0.35;

    // Pause auto-rotate briefly while user drags
    let userDragging = false;
    const onControlStart = () => {
      userDragging = true;
      controls.autoRotate = false;
    };
    const onControlEnd = () => {
      userDragging = false;
    };
    controls.addEventListener('start', onControlStart);
    controls.addEventListener('end', onControlEnd);

    // Smooth camera reset support
    let isResettingCam = false;
    resetCameraFnRef.current = () => {
      isResettingCam = true;
    };

    // Lighting — Linear dark architectural studio + Anthropic warm terracotta rim
    scene.add(new THREE.AmbientLight(0xd8dee9, 0.75));
    const keyLight = new THREE.DirectionalLight(0xf4f1ea, 1.3);
    keyLight.position.set(8, 12, 10);
    scene.add(keyLight);

    const warmRim = new THREE.PointLight(0xd97757, 2.2, 24);
    warmRim.position.set(-6, 4, -5);
    scene.add(warmRim);

    const coolFill = new THREE.PointLight(0x6b9bd2, 1.8, 24);
    coolFill.position.set(7, 1, 6);
    scene.add(coolFill);

    // Subtle blueprint floor grid
    const grid = new THREE.GridHelper(18, 24, 0x242a35, 0x151921);
    grid.position.y = -3.45;
    const gridMats = Array.isArray(grid.material) ? grid.material : [grid.material];
    gridMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.45;
    });
    scene.add(grid);

    // Root architecture tower
    const tower = new THREE.Group();
    scene.add(tower);

    // Track clickable meshes and strata groups for exploded-view lerping & selection highlight
    const pickableMeshes: THREE.Object3D[] = [];
    const moduleVisuals: Record<
      QwenModuleId,
      {
        meshes: THREE.Mesh[];
        edges: THREE.LineSegments[];
      }
    > = {
      'input-norm': { meshes: [], edges: [] },
      'gdn-stack': { meshes: [], edges: [] },
      'gated-attn': { meshes: [], edges: [] },
      'moe-grid': { meshes: [], edges: [] },
      'mtp-head': { meshes: [], edges: [] },
    };

    const registerVisual = (
      id: QwenModuleId,
      mesh: THREE.Mesh,
      edge?: THREE.LineSegments
    ) => {
      mesh.userData.moduleId = id;
      pickableMeshes.push(mesh);
      moduleVisuals[id].meshes.push(mesh);
      if (edge) {
        edge.userData.moduleId = id;
        moduleVisuals[id].edges.push(edge);
      }
    };

    // =========================================================================
    // STRATUM 0: Input Embedding + Zero-Centered RMSNorm
    // =========================================================================
    const stratumInput = new THREE.Group();
    tower.add(stratumInput);
    {
      const base = createBlueprintBox(
        4.2,
        0.3,
        2.7,
        0x161a22,
        0x9aa3b2,
        0.72,
        0.55,
        'input-norm'
      );
      stratumInput.add(base.group);
      registerVisual('input-norm', base.mesh, base.wireframe);

      const normRail = createBlueprintBox(
        3.6,
        0.08,
        0.22,
        0xa0a8b4,
        0xf4f1ea,
        0.55,
        0.85,
        'input-norm'
      );
      normRail.group.position.set(0, 0.2, 1.05);
      stratumInput.add(normRail.group);
      registerVisual('input-norm', normRail.mesh, normRail.wireframe);
    }

    // =========================================================================
    // STRATUM 1 (3 LAYERS): 3× Gated DeltaNet (GDN) + O(1) Constant State Cubes
    // =========================================================================
    const gdnLayerGroups: THREE.Group[] = [];
    const gdnStateCubes: THREE.Mesh[] = [];
    for (let i = 0; i < 3; i++) {
      const layerGrp = new THREE.Group();
      tower.add(layerGrp);
      gdnLayerGroups.push(layerGrp);

      // Main linear-attention deck
      const deck = createBlueprintBox(
        4.2,
        0.24,
        2.7,
        0x122620,
        0x6cb894,
        0.52,
        0.72,
        'gdn-stack'
      );
      layerGrp.add(deck.group);
      registerVisual('gdn-stack', deck.mesh, deck.wireframe);

      // Delta-rule inner signal bar
      const bar = createBlueprintBox(
        3.4,
        0.06,
        0.14,
        0x6cb894,
        0x9be3bf,
        0.65,
        0.85,
        'gdn-stack'
      );
      bar.group.position.set(0, 0.15, 1.1);
      layerGrp.add(bar.group);
      registerVisual('gdn-stack', bar.mesh, bar.wireframe);

      // Fixed O(1) Recurrent State Cube mounted on right flank
      const stateCube = createBlueprintBox(
        0.78,
        0.38,
        0.78,
        0x1e4d3c,
        0x6cb894,
        0.68,
        0.95,
        'gdn-stack'
      );
      stateCube.group.position.set(2.95, 0, 0);
      layerGrp.add(stateCube.group);
      registerVisual('gdn-stack', stateCube.mesh, stateCube.wireframe);
      gdnStateCubes.push(stateCube.mesh);

      // Conduit line connecting layer deck to O(1) state cube
      const connGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(2.1, 0, 0),
        new THREE.Vector3(2.56, 0, 0),
      ]);
      const connLine = new THREE.Line(
        connGeom,
        new THREE.LineBasicMaterial({
          color: 0x6cb894,
          transparent: true,
          opacity: 0.65,
        })
      );
      layerGrp.add(connLine);
    }

    // =========================================================================
    // STRATUM 2 (LAYER 4 / 4): 1× Gated Full Attention + Morphing O(N) KV Slab
    // =========================================================================
    const stratumAttn = new THREE.Group();
    tower.add(stratumAttn);

    let kvSlabGroup: THREE.Group;
    {
      const deck = createBlueprintBox(
        4.2,
        0.3,
        2.7,
        0x142234,
        0x6b9bd2,
        0.62,
        0.85,
        'gated-attn'
      );
      stratumAttn.add(deck.group);
      registerVisual('gated-attn', deck.mesh, deck.wireframe);

      // Sigmoid Output Gate Bar along front
      const gateBar = createBlueprintBox(
        3.8,
        0.1,
        0.18,
        0x6b9bd2,
        0xb4d4f7,
        0.75,
        0.95,
        'gated-attn'
      );
      gateBar.group.position.set(0, 0.2, 1.15);
      stratumAttn.add(gateBar.group);
      registerVisual('gated-attn', gateBar.mesh, gateBar.wireframe);

      // Dynamic O(N) KV Cache Slab on right flank (grows dramatically in 1M mode!)
      kvSlabGroup = new THREE.Group();
      kvSlabGroup.position.set(2.95, 0, 0);
      stratumAttn.add(kvSlabGroup);

      const kvSlab = createBlueprintBox(
        0.88,
        0.42,
        1.15,
        0x21446b,
        0x6b9bd2,
        0.58,
        0.95,
        'gated-attn'
      );
      kvSlabGroup.add(kvSlab.group);
      registerVisual('gated-attn', kvSlab.mesh, kvSlab.wireframe);

      // Conduit line
      const connGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(2.1, 0, 0),
        new THREE.Vector3(2.51, 0, 0),
      ]);
      const connLine = new THREE.Line(
        connGeom,
        new THREE.LineBasicMaterial({
          color: 0x6b9bd2,
          transparent: true,
          opacity: 0.75,
        })
      );
      stratumAttn.add(connLine);
    }

    // =========================================================================
    // STRATUM 3: High-Sparsity MoE Matrix (96 micro-experts + 1 Shared Expert)
    // =========================================================================
    const stratumMoe = new THREE.Group();
    tower.add(stratumMoe);

    interface ExpertUnit {
      group: THREE.Group;
      mesh: THREE.Mesh;
      mat: THREE.MeshPhysicalMaterial;
      edgesMat: THREE.LineBasicMaterial;
      basePos: THREE.Vector3;
    }

    const experts: ExpertUnit[] = [];
    {
      // Subtle carrier tray
      const tray = createBlueprintBox(
        4.6,
        0.08,
        3.1,
        0x111318,
        0x3a404c,
        0.65,
        0.5,
        'moe-grid'
      );
      tray.group.position.y = -0.14;
      stratumMoe.add(tray.group);
      registerVisual('moe-grid', tray.mesh, tray.wireframe);

      // 12 x 8 = 96 routed expert micro-cubes
      const cols = 12;
      const rows = 8;
      const spacingX = 0.34;
      const spacingZ = 0.34;
      const startX = -((cols - 1) * spacingX) / 2;
      const startZ = -((rows - 1) * spacingZ) / 2;

      const cubeGeom = new THREE.BoxGeometry(0.24, 0.24, 0.24);
      const cubeEdgesGeom = new THREE.EdgesGeometry(cubeGeom);

      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          // Leave central 2x2 slot open for Shared Expert core
          if ((r === 3 || r === 4) && (c === 5 || c === 6)) continue;

          const x = startX + c * spacingX;
          const z = startZ + r * spacingZ;
          const grp = new THREE.Group();
          grp.position.set(x, 0.04, z);

          const mat = new THREE.MeshPhysicalMaterial({
            color: 0x161921,
            emissive: 0x000000,
            transparent: true,
            opacity: 0.72,
            roughness: 0.3,
            metalness: 0.25,
          });
          const mesh = new THREE.Mesh(cubeGeom, mat);
          mesh.userData = { moduleId: 'moe-grid', baseOpacity: 0.72 };

          const edgesMat = new THREE.LineBasicMaterial({
            color: 0x3b4252,
            transparent: true,
            opacity: 0.45,
          });
          const wire = new THREE.LineSegments(cubeEdgesGeom, edgesMat);
          wire.userData = { moduleId: 'moe-grid', baseEdgeOpacity: 0.45 };

          grp.add(mesh);
          grp.add(wire);
          stratumMoe.add(grp);

          registerVisual('moe-grid', mesh, wire);
          experts.push({
            group: grp,
            mesh,
            mat,
            edgesMat,
            basePos: new THREE.Vector3(x, 0.04, z),
          });
        }
      }

      // Always-Active Shared Expert Core in the center (warm amber gold)
      const shared = createBlueprintBox(
        0.58,
        0.38,
        0.58,
        0xdfb06e,
        0xf7dcb0,
        0.78,
        0.95,
        'moe-grid'
      );
      shared.group.position.set(0, 0.11, 0);
      stratumMoe.add(shared.group);
      registerVisual('moe-grid', shared.mesh, shared.wireframe);
    }

    // Dynamic curved routing arcs inside MoE stratum
    const routingArcGroup = new THREE.Group();
    stratumMoe.add(routingArcGroup);
    let activeExpertIndices: number[] = [5, 29, 61, 82];

    const rebuildRoutingArcs = (indices: number[]) => {
      while (routingArcGroup.children.length > 0) {
        const child = routingArcGroup.children.pop() as THREE.Line;
        child.geometry.dispose();
        (child.material as THREE.Material).dispose();
      }

      indices.forEach((idx) => {
        const exp = experts[idx];
        if (!exp) return;
        const start = new THREE.Vector3(0, -0.35, 0);
        const end = new THREE.Vector3(exp.basePos.x, 0.18, exp.basePos.z);
        const mid = new THREE.Vector3(
          exp.basePos.x * 0.55,
          0.52,
          exp.basePos.z * 0.55
        );
        const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
        const points = curve.getPoints(20);
        const geom = new THREE.BufferGeometry().setFromPoints(points);
        const mat = new THREE.LineBasicMaterial({
          color: 0xd97757,
          transparent: true,
          opacity: 0.85,
        });
        routingArcGroup.add(new THREE.Line(geom, mat));
      });
    };
    rebuildRoutingArcs(activeExpertIndices);

    // =========================================================================
    // STRATUM 4: Top MTP Multi-Token Prediction Head
    // =========================================================================
    const stratumMtp = new THREE.Group();
    tower.add(stratumMtp);
    const mtpPrisms: THREE.Group[] = [];
    {
      const head = createBlueprintBox(
        2.7,
        0.24,
        1.7,
        0x261712,
        0xd97757,
        0.65,
        0.9,
        'mtp-head'
      );
      stratumMtp.add(head.group);
      registerVisual('mtp-head', head.mesh, head.wireframe);

      // 3 speculative parallel token prediction prisms (t+1, t+2, t+3)
      [-0.75, 0, 0.75].forEach((offsetX) => {
        const prism = createBlueprintBox(
          0.34,
          0.34,
          0.34,
          0xd97757,
          0xf4f1ea,
          0.62,
          0.95,
          'mtp-head'
        );
        prism.group.position.set(offsetX, 0.56, 0);
        stratumMtp.add(prism.group);
        registerVisual('mtp-head', prism.mesh, prism.wireframe);
        mtpPrisms.push(prism.group);
      });
    }

    // =========================================================================
    // CENTRAL RESIDUAL SPINE + ANIMATED TOKEN PARTICLES
    // =========================================================================
    const spineGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -2.8, 0),
      new THREE.Vector3(0, 3.6, 0),
    ]);
    const spineLine = new THREE.Line(
      spineGeom,
      new THREE.LineBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.14,
      })
    );
    tower.add(spineLine);

    const particleCount = 22;
    const particleGeom = new THREE.SphereGeometry(0.055, 10, 10);
    const particles: {
      mesh: THREE.Mesh;
      mat: THREE.MeshBasicMaterial;
      phase: number;
      radialX: number;
      radialZ: number;
    }[] = [];

    for (let i = 0; i < particleCount; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x6cb894,
        transparent: true,
        opacity: 0.85,
      });
      const mesh = new THREE.Mesh(particleGeom, mat);
      const angle = (i / particleCount) * Math.PI * 2 * 3;
      const radius = 0.08 + (i % 3) * 0.08;
      particles.push({
        mesh,
        mat,
        phase: i / particleCount,
        radialX: Math.cos(angle) * radius,
        radialZ: Math.sin(angle) * radius,
      });
      tower.add(mesh);
    }

    // =========================================================================
    // RAYCASTER INTERACTION (Click & Hover)
    // =========================================================================
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };

    const getHitModule = (clientX: number, clientY: number): QwenModuleId | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickableMeshes, false);
      if (hits.length > 0) {
        return (hits[0].object.userData.moduleId as QwenModuleId) ?? null;
      }
      return null;
    };

    const onPointerMove = (e: PointerEvent) => {
      if (userDragging) return;
      const hit = getHitModule(e.clientX, e.clientY);
      setHoveredModule(hit);
      renderer.domElement.style.cursor = hit ? 'pointer' : 'grab';
    };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos = { x: e.clientX, y: e.clientY };
    };

    const onPointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(
        e.clientX - pointerDownPos.x,
        e.clientY - pointerDownPos.y
      );
      // Only treat as a click if pointer moved less than 6px (not an orbit drag)
      if (dist < 6) {
        const hit = getHitModule(e.clientX, e.clientY);
        if (hit) {
          stateRef.current.onSelectModule(hit);
        }
      }
    };

    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    // Responsive ResizeObserver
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
    // ANIMATION LOOP (60fps smooth lerping)
    // =========================================================================
    const clock = new THREE.Clock();
    let elapsedPlaying = 0;
    let lastRouteHop = 0;
    let animFrameId = 0;

    // Compact vs Exploded Y positions
    const compactY = {
      input: -2.55,
      gdn: [-1.75, -1.05, -0.35],
      attn: 0.45,
      moe: 1.55,
      mtp: 2.75,
    };
    const explodedY = {
      input: -2.85,
      gdn: [-1.9, -1.0, -0.1],
      attn: 0.85,
      moe: 1.95,
      mtp: 3.05,
    };

    // Initialize positions
    stratumInput.position.y = compactY.input;
    gdnLayerGroups.forEach((g, idx) => (g.position.y = compactY.gdn[idx]));
    stratumAttn.position.y = compactY.attn;
    stratumMoe.position.y = compactY.moe;
    stratumMtp.position.y = compactY.mtp;

    const activeColor = new THREE.Color(0xd97757);
    const activeEdgeColor = new THREE.Color(0xf7b9a1);
    const idleColor = new THREE.Color(0x161921);
    const idleEdgeColor = new THREE.Color(0x3b4252);

    const animate = () => {
      animFrameId = requestAnimationFrame(animate);
      const dt = Math.min(clock.getDelta(), 0.05);
      const { exploded: isExp, contextMode: ctxMode, isPlaying: playing, selectedModule: sel } =
        stateRef.current;

      if (playing) {
        elapsedPlaying += dt;
      }

      // Smooth camera reset
      if (isResettingCam) {
        camera.position.lerp(DEFAULT_CAM_POS, 0.1);
        controls.target.lerp(DEFAULT_TARGET, 0.1);
        if (camera.position.distanceTo(DEFAULT_CAM_POS) < 0.05) {
          isResettingCam = false;
          controls.autoRotate = true;
        }
      }

      // Smooth Exploded View vertical interpolation + subtle zoom-fit scale so MTP/RMSNorm never clip
      const targetY = isExp ? explodedY : compactY;
      const targetTowerScale = isExp ? 0.9 : 1.0;
      const nextScale = THREE.MathUtils.lerp(tower.scale.x, targetTowerScale, 0.09);
      tower.scale.set(nextScale, nextScale, nextScale);
      stratumInput.position.y = THREE.MathUtils.lerp(stratumInput.position.y, targetY.input, 0.09);
      gdnLayerGroups.forEach((g, idx) => {
        g.position.y = THREE.MathUtils.lerp(g.position.y, targetY.gdn[idx], 0.09);
      });
      stratumAttn.position.y = THREE.MathUtils.lerp(stratumAttn.position.y, targetY.attn, 0.09);
      stratumMoe.position.y = THREE.MathUtils.lerp(stratumMoe.position.y, targetY.moe, 0.09);
      stratumMtp.position.y = THREE.MathUtils.lerp(stratumMtp.position.y, targetY.mtp, 0.09);

      // 16K vs 1M Context Morphing:
      // Layer 4 Full Attention KV Slab expands dramatically O(N), while Layers 1-3 GDN cubes stay constant O(1)!
      const targetKvScaleZ = ctxMode === '1M' ? 3.2 : 1.0;
      const targetKvScaleX = ctxMode === '1M' ? 1.55 : 1.0;
      kvSlabGroup.scale.z = THREE.MathUtils.lerp(kvSlabGroup.scale.z, targetKvScaleZ, 0.08);
      kvSlabGroup.scale.x = THREE.MathUtils.lerp(kvSlabGroup.scale.x, targetKvScaleX, 0.08);

      // Gentle breathing pulse on fixed O(1) GDN state cubes to show constant-size state update
      gdnStateCubes.forEach((cube, idx) => {
        const s = 1 + Math.sin(elapsedPlaying * 2.4 + idx * 1.1) * 0.035;
        cube.scale.set(s, s, s);
      });

      // Dynamic MoE Sparse Routing (4.3% activation hop every 1.6s)
      if (playing && elapsedPlaying - lastRouteHop > 1.6) {
        lastRouteHop = elapsedPlaying;
        const chosen = new Set<number>();
        while (chosen.size < 4 && chosen.size < experts.length) {
          chosen.add(Math.floor(Math.random() * experts.length));
        }
        activeExpertIndices = Array.from(chosen);
        rebuildRoutingArcs(activeExpertIndices);
      }

      // Animate MoE expert cubes (active ones glow warm terracotta & elevate slightly)
      experts.forEach((exp, idx) => {
        const isActive = activeExpertIndices.includes(idx);
        const targetLift = isActive ? 0.16 : 0.04;
        exp.group.position.y = THREE.MathUtils.lerp(exp.group.position.y, targetLift, 0.12);
        exp.mat.color.lerp(isActive ? activeColor : idleColor, 0.12);
        exp.edgesMat.color.lerp(isActive ? activeEdgeColor : idleEdgeColor, 0.12);
        exp.edgesMat.opacity = THREE.MathUtils.lerp(
          exp.edgesMat.opacity,
          isActive ? 0.95 : sel === 'moe-grid' ? 0.52 : 0.28,
          0.12
        );
      });

      // Gentle hover on MTP speculative prisms
      mtpPrisms.forEach((p, idx) => {
        p.position.y = 0.56 + Math.sin(elapsedPlaying * 2.6 + idx * 0.9) * 0.06;
        p.rotation.y = elapsedPlaying * 0.4 + idx * 0.5;
      });

      // Selection emphasis across strata
      (Object.keys(moduleVisuals) as QwenModuleId[]).forEach((modId) => {
        const isSel = modId === sel;
        const { edges } = moduleVisuals[modId];
        if (modId === 'moe-grid') return; // MoE handles its own dynamic expert glow
        edges.forEach((line) => {
          const mat = line.material as THREE.LineBasicMaterial;
          const base = (line.userData.baseEdgeOpacity as number) ?? 0.7;
          const desired = isSel ? Math.min(1, base + 0.25) : base * 0.42;
          mat.opacity = THREE.MathUtils.lerp(mat.opacity, desired, 0.1);
        });
      });

      // Rising token particles along residual stream
      const minY = stratumInput.position.y;
      const maxY = stratumMtp.position.y + 0.6;
      const span = maxY - minY;
      particles.forEach((p) => {
        const t = (p.phase + elapsedPlaying * 0.22) % 1;
        const y = minY + t * span;
        p.mesh.position.set(p.radialX, y, p.radialZ);

        // Color transitions by stratum
        if (y < stratumAttn.position.y - 0.2) {
          p.mat.color.setHex(0x6cb894); // GDN Emerald
        } else if (y < stratumMoe.position.y - 0.3) {
          p.mat.color.setHex(0x6b9bd2); // Full Attn Steel Blue
        } else {
          p.mat.color.setHex(0xd97757); // MoE / MTP Terracotta
        }
        p.mat.opacity = Math.sin(t * Math.PI) * 0.9;
      });

      controls.update();
      renderer.render(scene, camera);
    };

    animate();

    return () => {
      cancelAnimationFrame(animFrameId);
      resizeObserver.disconnect();
      controls.removeEventListener('start', onControlStart);
      controls.removeEventListener('end', onControlEnd);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  if (webglError) {
    return (
      <div className="h-[460px] flex items-center justify-center text-center p-8 text-[#9399A2] text-[13px]">
        当前浏览器环境暂不支持 WebGL 3D 渲染，你可以继续浏览下方 2D 交互模拟器。
      </div>
    );
  }

  return (
    <div className="relative w-full h-[460px] sm:h-[520px] select-none">
      {/* Subtle radial architectural studio glow behind the 3D tower */}
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(circle at 48% 48%, rgba(108, 184, 148, 0.08) 0%, rgba(107, 155, 210, 0.05) 38%, rgba(8, 9, 10, 0) 72%)',
        }}
      />

      <div ref={containerRef} className="w-full h-full" />

      {/* Top-left floating HUD status / hover badge */}
      <div className="absolute top-4 left-4 pointer-events-none flex flex-col gap-1.5">
        <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-md bg-[#08090A]/80 backdrop-blur border border-white/[0.09] font-mono text-[10.5px] text-[#F4F1EA]">
          <span className="w-1.5 h-1.5 rounded-full bg-[#6CB894] animate-pulse" />
          <span>
            {hoveredModule
              ? `点击聚焦：${MODULE_LABELS[hoveredModule]}`
              : `当前选中：${MODULE_LABELS[selectedModule]}`}
          </span>
        </div>
        <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-md bg-[#08090A]/70 border border-white/[0.06] font-mono text-[10px] text-[#9399A2]">
          <span>
            右侧块对比：
            <span className="text-[#6CB894]">青 = O(1) 恒定状态</span> ·{' '}
            <span className="text-[#6B9BD2]">
              蓝 = {contextMode} KV 平面
            </span>
          </span>
        </div>
      </div>

      {/* Bottom-left interaction hint */}
      <div className="absolute bottom-3.5 left-4 pointer-events-none font-mono text-[10px] text-[#5E6570]">
        左键拖拽旋转 · 滚轮缩放 · 点击任意 3D 层级拆解详情
      </div>
    </div>
  );
}
