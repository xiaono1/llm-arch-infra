import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { QWEN35_STAGES, type QwenStageId } from '../../data/qwen35Modules';

interface Qwen35CanvasProps {
  activeStage: QwenStageId;
  onSelectStage: (id: QwenStageId) => void;
  exploded: boolean;
  contextMode: '16K' | '1M';
  isPlaying: boolean;
  resetSignal: number;
}

interface ProjectedLabelDef {
  id: string;
  stageId: QwenStageId;
  title: string;
  shape: string;
  accent: string;
  getWorldPos: () => THREE.Vector3;
}

function createSolidBlock(
  w: number,
  h: number,
  d: number,
  fillHex: number,
  edgeHex: number,
  fillOpacity: number,
  edgeOpacity: number,
  stageId: QwenStageId
) {
  const group = new THREE.Group();
  const geom = new THREE.BoxGeometry(w, h, d);
  const mat = new THREE.MeshPhysicalMaterial({
    color: fillHex,
    transparent: true,
    opacity: fillOpacity,
    roughness: 0.35,
    metalness: 0.18,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geom, mat);
  mesh.userData = { stageId, baseOpacity: fillOpacity };

  const edgesMat = new THREE.LineBasicMaterial({
    color: edgeHex,
    transparent: true,
    opacity: edgeOpacity,
  });
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geom), edgesMat);
  edges.userData = { stageId, baseEdgeOpacity: edgeOpacity };

  group.add(mesh);
  group.add(edges);
  return { group, mesh, edges, mat, edgesMat };
}

function createArrowLine(
  points: THREE.Vector3[],
  color: number,
  opacity = 0.65
) {
  const geom = new THREE.BufferGeometry().setFromPoints(points);
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity,
  });
  return new THREE.Line(geom, mat);
}

export default function Qwen35Canvas({
  activeStage,
  onSelectStage,
  exploded,
  contextMode,
  isPlaying,
  resetSignal,
}: Qwen35CanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const labelNodesRef = useRef<Record<string, HTMLButtonElement | null>>({});
  const packetBadgeRef = useRef<HTMLDivElement | null>(null);
  const [webglError, setWebglError] = useState(false);

  const stateRef = useRef({
    activeStage,
    onSelectStage,
    exploded,
    contextMode,
    isPlaying,
  });
  stateRef.current = {
    activeStage,
    onSelectStage,
    exploded,
    contextMode,
    isPlaying,
  };

  const resetCamRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (resetSignal > 0 && resetCamRef.current) {
      resetCamRef.current();
    }
  }, [resetSignal]);

  // 7 clean 3D-projected semantic annotations pinned to real blocks
  const labelSpecs: Omit<ProjectedLabelDef, 'getWorldPos'>[] = [
    {
      id: 'lbl-emb',
      stageId: 'embedding',
      title: 'Input Embedding',
      shape: '[B, S, 4096]',
      accent: '#A0A8B4',
    },
    {
      id: 'lbl-60l',
      stageId: 'macro-60l',
      title: '60L = 15×(3:1)',
      shape: '45 GDN + 15 Attn',
      accent: '#6CB894',
    },
    {
      id: 'lbl-gdn',
      stageId: 'gdn-block',
      title: 'L1–L3 · Gated DeltaNet',
      shape: 'Sₜ: [B, 64, 128, 128]',
      accent: '#6CB894',
    },
    {
      id: 'lbl-attn',
      stageId: 'gated-attn-block',
      title: 'L4 · Gated Full Attn',
      shape: '32Q:2KV · KV:[B,2,S,256]',
      accent: '#6B9BD2',
    },
    {
      id: 'lbl-moe',
      stageId: 'moe-ffn',
      title: '每层配对 MoE FFN',
      shape: '512E · Top-10+1 · d_ff=1024',
      accent: '#D97757',
    },
    {
      id: 'lbl-lm',
      stageId: 'lm-head',
      title: 'LM Head',
      shape: '[B, S, 248320]',
      accent: '#DFB06E',
    },
    {
      id: 'lbl-mtp',
      stageId: 'mtp-branch',
      title: 'MTP Branch',
      shape: 'Concat[8192]→Proj→LM Head',
      accent: '#E5957A',
    },
  ];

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
      34,
      container.clientWidth / Math.max(container.clientHeight, 1),
      0.1,
      120
    );
    // Clean architectural front-3/4 angle so top-to-bottom flow & 60L spine read immediately
    const DEFAULT_CAM_POS = new THREE.Vector3(4.2, 1.4, 15.6);
    const DEFAULT_TARGET = new THREE.Vector3(0.2, 0.0, 0);
    camera.position.copy(DEFAULT_CAM_POS);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 7.5;
    controls.maxDistance = 24;
    controls.maxPolarAngle = Math.PI * 0.68;
    controls.minPolarAngle = Math.PI * 0.22;
    controls.target.copy(DEFAULT_TARGET);
    // Keep stable (no dizzy spinning!) so user can actually study the architecture diagram
    controls.autoRotate = false;

    let isResettingCam = false;
    resetCamRef.current = () => {
      isResettingCam = true;
    };

    // Crisp studio lighting
    scene.add(new THREE.AmbientLight(0xdce2ec, 0.85));
    const keyLight = new THREE.DirectionalLight(0xf4f1ea, 1.25);
    keyLight.position.set(8, 12, 12);
    scene.add(keyLight);

    const warmRim = new THREE.PointLight(0xd97757, 1.8, 28);
    warmRim.position.set(-7, -2, 6);
    scene.add(warmRim);

    const coolFill = new THREE.PointLight(0x6b9bd2, 1.6, 28);
    coolFill.position.set(8, 2, 6);
    scene.add(coolFill);

    // Subtle back coordinate plane for engineering schematic depth
    const backGrid = new THREE.GridHelper(18, 18, 0x202631, 0x131720);
    backGrid.rotation.x = Math.PI / 2;
    backGrid.position.set(0, 0, -2.6);
    const gMats = Array.isArray(backGrid.material)
      ? backGrid.material
      : [backGrid.material];
    gMats.forEach((m) => {
      m.transparent = true;
      m.opacity = 0.35;
    });
    scene.add(backGrid);

    const root = new THREE.Group();
    scene.add(root);

    const pickables: THREE.Object3D[] = [];
    const stageEdges: Record<QwenStageId, THREE.LineSegments[]> = {
      embedding: [],
      'macro-60l': [],
      'gdn-block': [],
      'gated-attn-block': [],
      'moe-ffn': [],
      'lm-head': [],
      'mtp-branch': [],
    };

    const track = (
      id: QwenStageId,
      mesh: THREE.Mesh,
      edges?: THREE.LineSegments
    ) => {
      mesh.userData.stageId = id;
      pickables.push(mesh);
      if (edges) {
        edges.userData.stageId = id;
        stageEdges[id].push(edges);
      }
    };

    // =========================================================================
    // LEFT COLUMN (x = -4.2): TRUE 60-LAYER MACRO SPINE = 15 × (3 GDN + 1 Attn)
    // =========================================================================
    const spineGroup = new THREE.Group();
    spineGroup.position.set(-4.35, 0, 0);
    root.add(spineGroup);

    const totalLayers = 60;
    const spineTopY = 3.65;
    const spineBottomY = -3.55;
    const layerPitch = (spineTopY - spineBottomY) / totalLayers;

    const gdnSliceGeom = new THREE.BoxGeometry(0.95, layerPitch * 0.62, 0.45);
    const attnSliceGeom = new THREE.BoxGeometry(1.12, layerPitch * 0.72, 0.55);

    for (let l = 0; l < totalLayers; l++) {
      const y = spineTopY - (l + 0.5) * layerPitch;
      const isFullAttn = (l + 1) % 4 === 0; // Every 4th layer (L4, L8, ..., L60)
      const inFirstMacro = l < 4;

      const mat = new THREE.MeshPhysicalMaterial({
        color: isFullAttn ? 0x6b9bd2 : 0x6cb894,
        transparent: true,
        opacity: inFirstMacro ? 0.92 : isFullAttn ? 0.58 : 0.36,
        roughness: 0.3,
        metalness: 0.2,
      });
      const slice = new THREE.Mesh(
        isFullAttn ? attnSliceGeom : gdnSliceGeom,
        mat
      );
      slice.position.set(0, y, 0);
      spineGroup.add(slice);
      track('macro-60l', slice);
    }

    // Highlight bracket around Macro-Block #1 (Layers L1–L4 at top of 60L spine)
    const macroBracketH = layerPitch * 4.4;
    const macroBracketY = spineTopY - layerPitch * 2;
    const bracket = createSolidBlock(
      1.38,
      macroBracketH,
      0.72,
      0xffffff,
      0xf4f1ea,
      0.04,
      0.85,
      'macro-60l'
    );
    bracket.group.position.set(0, macroBracketY, 0);
    spineGroup.add(bracket.group);
    track('macro-60l', bracket.mesh, bracket.edges);

    // Zoom-out callout lines connecting Macro-Block #1 on Left 60L Spine to Center Detailed 4-Layer Block
    const zoomTopLine = createArrowLine(
      [
        new THREE.Vector3(-3.65, macroBracketY + macroBracketH / 2, 0),
        new THREE.Vector3(-2.15, 2.55, 0),
      ],
      0x6cb894,
      0.42
    );
    const zoomBotLine = createArrowLine(
      [
        new THREE.Vector3(-3.65, macroBracketY - macroBracketH / 2, 0),
        new THREE.Vector3(-2.15, -1.55, 0),
      ],
      0x6b9bd2,
      0.42
    );
    root.add(zoomTopLine, zoomBotLine);

    // =========================================================================
    // CENTER-RIGHT MAIN ARCHITECTURE (TOP → BOTTOM FLOW, x centered around 0.6)
    // =========================================================================
    const MAIN_X = 0.25;

    // 1. TOP: Input Embedding [B, S, 4096]
    const grpEmbedding = new THREE.Group();
    grpEmbedding.position.set(MAIN_X, 3.65, 0);
    root.add(grpEmbedding);
    {
      const emb = createSolidBlock(
        4.1,
        0.42,
        1.1,
        0x191d26,
        0xa0a8b4,
        0.78,
        0.8,
        'embedding'
      );
      grpEmbedding.add(emb.group);
      track('embedding', emb.mesh, emb.edges);
    }

    // 2. MACRO-BLOCK DETAIL: 4 REAL LAYERS (L1..L3 = GDN + MoE, L4 = Gated Full Attn + MoE)
    // Inside each layer, LEFT half = Token Mixer (GDN or Full Attn), RIGHT half = Paired 512-Expert MoE!
    // Data enters Mixer on left, passes right into paired MoE, then drops DOWN into next layer!
    interface LayerNodes {
      group: THREE.Group;
      isAttn: boolean;
      kvSlab?: THREE.Group;
      stateCube?: THREE.Mesh;
      moeCells: { mesh: THREE.Mesh; mat: THREE.MeshPhysicalMaterial }[];
    }
    const detailLayers: LayerNodes[] = [];

    for (let i = 0; i < 4; i++) {
      const isAttn = i === 3;
      const layerGrp = new THREE.Group();
      root.add(layerGrp);

      const stageMixer: QwenStageId = isAttn ? 'gated-attn-block' : 'gdn-block';

      // Left Sub-block: Token Mixer (GDN or Gated Full Attn) at x = -1.05
      const mixer = createSolidBlock(
        2.05,
        0.52,
        1.15,
        isAttn ? 0x14263b : 0x112921,
        isAttn ? 0x6b9bd2 : 0x6cb894,
        0.65,
        0.88,
        stageMixer
      );
      mixer.group.position.set(MAIN_X - 1.12, 0, 0);
      layerGrp.add(mixer.group);
      track(stageMixer, mixer.mesh, mixer.edges);

      // Left-front tiny Norm strip
      const normStrip = createSolidBlock(
        0.12,
        0.52,
        1.15,
        0xa0a8b4,
        0xf4f1ea,
        0.5,
        0.7,
        stageMixer
      );
      normStrip.group.position.set(MAIN_X - 2.24, 0, 0);
      layerGrp.add(normStrip.group);
      track(stageMixer, normStrip.mesh, normStrip.edges);

      // Memory block attached directly behind/beside each Mixer to show O(1) vs O(N)
      let stateCube: THREE.Mesh | undefined;
      let kvSlab: THREE.Group | undefined;

      if (!isAttn) {
        // Fixed O(1) DeltaNet State Cube [B, 64, 128, 128] mounted cleanly on front-left (+Z) so 16K vs 1M contrast is foreground-visible
        const st = createSolidBlock(
          0.56,
          0.34,
          0.44,
          0x1e5742,
          0x6cb894,
          0.76,
          0.95,
          'gdn-block'
        );
        st.group.position.set(MAIN_X - 1.48, 0, 0.96);
        layerGrp.add(st.group);
        track('gdn-block', st.mesh, st.edges);
        stateCube = st.mesh;

        layerGrp.add(
          createArrowLine(
            [
              new THREE.Vector3(MAIN_X - 1.48, 0, 0.58),
              new THREE.Vector3(MAIN_X - 1.48, 0, 0.74),
            ],
            0x6cb894,
            0.75
          )
        );
      } else {
        // L4 Gated Full Attention: Output Gate bar on top-front + Morphing O(N) KV Cache Slab protruding forward in +Z!
        const gateBar = createSolidBlock(
          1.9,
          0.11,
          0.14,
          0x6b9bd2,
          0xc6e0ff,
          0.85,
          0.98,
          'gated-attn-block'
        );
        gateBar.group.position.set(MAIN_X - 1.12, 0.3, 0.52);
        layerGrp.add(gateBar.group);
        track('gated-attn-block', gateBar.mesh, gateBar.edges);

        kvSlab = new THREE.Group();
        kvSlab.position.set(MAIN_X - 1.48, 0, 0.74);
        layerGrp.add(kvSlab);

        const slab = createSolidBlock(
          0.62,
          0.36,
          0.54,
          0x23558a,
          0x8ec5ff,
          0.72,
          0.98,
          'gated-attn-block'
        );
        // Anchor back edge at z=0 so scaling z projects unmistakably forward toward the viewer in 1M mode
        slab.group.position.set(0, 0, 0.27);
        kvSlab.add(slab.group);
        track('gated-attn-block', slab.mesh, slab.edges);

        layerGrp.add(
          createArrowLine(
            [
              new THREE.Vector3(MAIN_X - 1.48, 0, 0.58),
              new THREE.Vector3(MAIN_X - 1.48, 0, 0.74),
            ],
            0x8ec5ff,
            0.9
          )
        );
      }

      // Horizontal residual link: Mixer → Paired MoE inside the SAME layer!
      layerGrp.add(
        createArrowLine(
          [
            new THREE.Vector3(MAIN_X - 0.08, 0, 0),
            new THREE.Vector3(MAIN_X + 0.36, 0, 0),
          ],
          0xf4f1ea,
          0.55
        )
      );

      // Right Sub-block: Paired 512-Expert MoE FFN (present on EVERY SINGLE LAYER!)
      const moeFrame = createSolidBlock(
        2.15,
        0.52,
        1.15,
        0x171414,
        0xd97757,
        0.52,
        0.72,
        'moe-ffn'
      );
      moeFrame.group.position.set(MAIN_X + 1.44, 0, 0);
      layerGrp.add(moeFrame.group);
      track('moe-ffn', moeFrame.mesh, moeFrame.edges);

      // 8 x 3 miniature expert grid inside each layer's MoE block (representing 512 routed + 1 shared)
      const moeCells: { mesh: THREE.Mesh; mat: THREE.MeshPhysicalMaterial }[] = [];
      const cellGeom = new THREE.BoxGeometry(0.18, 0.24, 0.22);
      for (let c = 0; c < 8; c++) {
        for (let r = 0; r < 3; r++) {
          const isShared = c === 0 && r === 1;
          const cellMat = new THREE.MeshPhysicalMaterial({
            color: isShared ? 0xdfb06e : 0x201c1c,
            transparent: true,
            opacity: isShared ? 0.92 : 0.65,
            roughness: 0.3,
          });
          const cell = new THREE.Mesh(cellGeom, cellMat);
          cell.position.set(
            MAIN_X + 0.62 + c * 0.235,
            0.02,
            -0.3 + r * 0.3
          );
          layerGrp.add(cell);
          track('moe-ffn', cell);
          if (!isShared) {
            moeCells.push({ mesh: cell, mat: cellMat });
          }
        }
      }

      // Residual Skip Arc curving cleanly over the top (+Y) of the layer so front (+Z) stays unobstructed
      const skipCurve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(MAIN_X - 2.1, 0.26, 0.0),
        new THREE.Vector3(MAIN_X + 0.25, 0.56, 0.0),
        new THREE.Vector3(MAIN_X + 2.5, 0.26, 0.0)
      );
      layerGrp.add(
        createArrowLine(skipCurve.getPoints(18), 0x8f98a6, 0.35)
      );

      detailLayers.push({ group: layerGrp, isAttn, kvSlab, stateCube, moeCells });
    }

    // 3. BOTTOM-LEFT: Final RMSNorm + LM Head [4096 → 248320]
    const grpLmHead = new THREE.Group();
    grpLmHead.position.set(MAIN_X - 1.0, -3.25, 0);
    root.add(grpLmHead);
    {
      const lm = createSolidBlock(
        2.3,
        0.56,
        1.15,
        0x261f14,
        0xdfb06e,
        0.72,
        0.9,
        'lm-head'
      );
      grpLmHead.add(lm.group);
      track('lm-head', lm.mesh, lm.edges);
    }

    // 4. BOTTOM-RIGHT: REAL MTP MODULE (Concat [8192] → Linear Proj [4096] → MTP Layer → Shared LM Head)
    const grpMtp = new THREE.Group();
    grpMtp.position.set(MAIN_X + 1.95, -3.25, 0);
    root.add(grpMtp);
    {
      // Stage A: Concat [h_t || Emb(x_{t+1})] -> 8192 (two joined halves!)
      const concatBlock = createSolidBlock(
        1.75,
        0.24,
        0.9,
        0x2a1813,
        0xe5957a,
        0.7,
        0.9,
        'mtp-branch'
      );
      concatBlock.group.position.set(0, 0.34, 0);
      grpMtp.add(concatBlock.group);
      track('mtp-branch', concatBlock.mesh, concatBlock.edges);

      // Stage B: Linear Proj (8192 -> 4096) + 1× MTP Transformer Block
      const mtpBlock = createSolidBlock(
        1.45,
        0.38,
        0.9,
        0x331b15,
        0xd97757,
        0.75,
        0.95,
        'mtp-branch'
      );
      mtpBlock.group.position.set(0, -0.14, 0);
      grpMtp.add(mtpBlock.group);
      track('mtp-branch', mtpBlock.mesh, mtpBlock.edges);

      // Explicit feedback wire routing MTP output into the Shared LM Head!
      const shareCurve = new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(-0.74, -0.14, 0.15),
        new THREE.Vector3(-1.25, -0.45, 0.55),
        new THREE.Vector3(-1.8, -0.05, 0.25)
      );
      grpMtp.add(createArrowLine(shareCurve.getPoints(16), 0xdfb06e, 0.85));
    }

    // Downward connecting vertical spine between strata (Embedding ↓ L1 ↓ L2 ↓ L3 ↓ L4 ↓ LM Head & MTP)
    const downSpine = createArrowLine(
      [
        new THREE.Vector3(MAIN_X, 3.4, 0),
        new THREE.Vector3(MAIN_X, -2.95, 0),
      ],
      0xffffff,
      0.18
    );
    root.add(downSpine);

    // =========================================================================
    // TOP-TO-BOTTOM FLOWING TENSOR PACKETS + ACTIVE HIGHLIGHT PACKET
    // =========================================================================
    const packetGeom = new THREE.SphereGeometry(0.11, 16, 16);
    const activePacketMat = new THREE.MeshBasicMaterial({ color: 0xf4f1ea });
    const activePacket = new THREE.Mesh(packetGeom, activePacketMat);
    root.add(activePacket);

    // Glowing halo ring around active tensor packet
    const haloGeom = new THREE.RingGeometry(0.16, 0.22, 24);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0xd97757,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.85,
    });
    const packetHalo = new THREE.Mesh(haloGeom, haloMat);
    activePacket.add(packetHalo);

    // Subtle secondary top-down stream particles
    const streamCount = 16;
    const streamGeom = new THREE.SphereGeometry(0.048, 10, 10);
    const streamDots: { mesh: THREE.Mesh; mat: THREE.MeshBasicMaterial; offset: number }[] = [];
    for (let i = 0; i < streamCount; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: 0x6cb894,
        transparent: true,
        opacity: 0.75,
      });
      const mesh = new THREE.Mesh(streamGeom, mat);
      root.add(mesh);
      streamDots.push({ mesh, mat, offset: i / streamCount });
    }

    // =========================================================================
    // RAYCASTER CLICK HANDLER
    // =========================================================================
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downXY = { x: 0, y: 0 };

    const pickStage = (cx: number, cy: number): QwenStageId | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((cx - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((cy - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      return hits.length > 0 ? (hits[0].object.userData.stageId as QwenStageId) : null;
    };

    const onPointerDown = (e: PointerEvent) => {
      downXY = { x: e.clientX, y: e.clientY };
    };
    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downXY.x, e.clientY - downXY.y) < 6) {
        const hit = pickStage(e.clientX, e.clientY);
        if (hit) stateRef.current.onSelectStage(hit);
      }
    };
    const onPointerMove = (e: PointerEvent) => {
      const hit = pickStage(e.clientX, e.clientY);
      renderer.domElement.style.cursor = hit ? 'pointer' : 'grab';
    };

    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('pointermove', onPointerMove);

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
    // ANIMATION & 3D→2D LABEL PROJECTION LOOP
    // =========================================================================
    const clock = new THREE.Clock();
    let playTime = 0;
    let lastMoeSwitch = 0;
    let activeMoeIdx = [2, 9, 17];
    let animId = 0;

    // Top-to-bottom Y coordinates for compact vs exploded view
    const compactLayersY = [2.25, 1.15, 0.05, -1.15];
    const explodedLayersY = [2.6, 1.3, 0.0, -1.4];

    detailLayers.forEach((dl, i) => (dl.group.position.y = compactLayersY[i]));

    const activeMoEColor = new THREE.Color(0xd97757);
    const idleMoEColor = new THREE.Color(0x201c1c);
    const projVec = new THREE.Vector3();

    const labelWorldResolvers: Record<string, () => THREE.Vector3> = {
      'lbl-emb': () => new THREE.Vector3(MAIN_X + 2.45, grpEmbedding.position.y, 0.2),
      'lbl-60l': () => new THREE.Vector3(-4.35, -3.95, 0.2),
      'lbl-gdn': () =>
        new THREE.Vector3(MAIN_X - 1.15, detailLayers[1].group.position.y + 0.44, 0.65),
      'lbl-attn': () =>
        new THREE.Vector3(MAIN_X - 1.25, detailLayers[3].group.position.y - 0.56, 0.85),
      'lbl-moe': () =>
        new THREE.Vector3(MAIN_X + 2.75, detailLayers[1].group.position.y, 0.2),
      'lbl-lm': () => new THREE.Vector3(MAIN_X - 1.0, grpLmHead.position.y - 0.56, 0.3),
      'lbl-mtp': () => new THREE.Vector3(MAIN_X + 2.05, grpMtp.position.y - 0.56, 0.3),
    };

    const getStagePacketTarget = (stage: QwenStageId): THREE.Vector3 => {
      switch (stage) {
        case 'embedding':
          return new THREE.Vector3(MAIN_X - 0.6, grpEmbedding.position.y - 0.22, 0.72);
        case 'macro-60l':
          return new THREE.Vector3(-3.65, macroBracketY, 0.45);
        case 'gdn-block':
          return new THREE.Vector3(MAIN_X - 1.12, detailLayers[0].group.position.y, 0.72);
        case 'gated-attn-block':
          return new THREE.Vector3(MAIN_X - 1.12, detailLayers[3].group.position.y + 0.16, 0.72);
        case 'moe-ffn':
          return new THREE.Vector3(MAIN_X + 1.44, detailLayers[2].group.position.y, 0.72);
        case 'lm-head':
          return new THREE.Vector3(MAIN_X - 1.0, grpLmHead.position.y, 0.72);
        case 'mtp-branch':
          return new THREE.Vector3(MAIN_X + 1.95, grpMtp.position.y + 0.1, 0.62);
      }
    };

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const dt = Math.min(clock.getDelta(), 0.05);
      const {
        exploded: isExp,
        contextMode: ctxMode,
        isPlaying: playing,
        activeStage: curStage,
      } = stateRef.current;

      if (playing) playTime += dt;

      if (isResettingCam) {
        camera.position.lerp(DEFAULT_CAM_POS, 0.1);
        controls.target.lerp(DEFAULT_TARGET, 0.1);
        if (camera.position.distanceTo(DEFAULT_CAM_POS) < 0.05) {
          isResettingCam = false;
        }
      }

      // Smooth Exploded View vertical spacing + gentle zoom-fit scale
      const targetYs = isExp ? explodedLayersY : compactLayersY;
      const targetScale = isExp ? 0.92 : 1.0;
      const s = THREE.MathUtils.lerp(root.scale.x, targetScale, 0.1);
      root.scale.set(s, s, s);

      grpEmbedding.position.y = THREE.MathUtils.lerp(
        grpEmbedding.position.y,
        isExp ? 4.05 : 3.55,
        0.1
      );
      grpLmHead.position.y = THREE.MathUtils.lerp(
        grpLmHead.position.y,
        isExp ? -3.45 : -3.05,
        0.1
      );
      grpMtp.position.y = THREE.MathUtils.lerp(
        grpMtp.position.y,
        isExp ? -3.45 : -3.05,
        0.1
      );

      detailLayers.forEach((dl, idx) => {
        dl.group.position.y = THREE.MathUtils.lerp(
          dl.group.position.y,
          targetYs[idx],
          0.1
        );
        if (dl.kvSlab) {
          // 16K vs 1M Context morphing on Layer 4 KV Cache Slab (shoots unmistakably forward in +Z!)
          const targetKvZ = ctxMode === '1M' ? 4.2 : 1.0;
          dl.kvSlab.scale.z = THREE.MathUtils.lerp(dl.kvSlab.scale.z, targetKvZ, 0.08);
        }
        if (dl.stateCube) {
          // O(1) constant state gently breathes without changing size
          const pulse = 1 + Math.sin(playTime * 2.5 + idx) * 0.03;
          dl.stateCube.scale.set(pulse, pulse, pulse);
        }
      });

      // Sparse MoE expert activation hop across all 4 paired MoE blocks
      if (playing && playTime - lastMoeSwitch > 1.4) {
        lastMoeSwitch = playTime;
        const set = new Set<number>();
        while (set.size < 3) set.add(Math.floor(Math.random() * 23));
        activeMoeIdx = Array.from(set);
      }

      detailLayers.forEach((dl, layerOffset) => {
        dl.moeCells.forEach((cell, cIdx) => {
          const lit = activeMoeIdx.includes((cIdx + layerOffset * 5) % 23);
          cell.mat.color.lerp(lit ? activeMoEColor : idleMoEColor, 0.14);
        });
      });

      // Highlight selected stage edges
      (Object.keys(stageEdges) as QwenStageId[]).forEach((sid) => {
        const isSel = sid === curStage;
        stageEdges[sid].forEach((edge) => {
          const mat = edge.material as THREE.LineBasicMaterial;
          const base = (edge.userData.baseEdgeOpacity as number) ?? 0.75;
          mat.opacity = THREE.MathUtils.lerp(
            mat.opacity,
            isSel ? 1.0 : base * 0.45,
            0.12
          );
        });
      });

      // TOP-TO-BOTTOM flowing data stream particles (Y goes HIGH -> LOW!)
      const topY = grpEmbedding.position.y - 0.1;
      const botY = grpLmHead.position.y + 0.1;
      const span = topY - botY;
      streamDots.forEach((d) => {
        const t = (d.offset + playTime * 0.2) % 1; // 0 = TOP, 1 = BOTTOM
        const y = topY - t * span;
        // Zig-zag slightly between Mixer (left) and MoE (right) as it descends
        const x =
          y > detailLayers[3].group.position.y - 0.4 && y < detailLayers[0].group.position.y + 0.3
            ? MAIN_X + Math.sin(t * Math.PI * 8) * 1.15
            : MAIN_X - (y < -2.3 ? 0.65 : 0);
        d.mesh.position.set(x, y, 0.65);

        if (y > detailLayers[2].group.position.y - 0.5) {
          d.mat.color.setHex(0x6cb894); // GDN Emerald
        } else if (y > detailLayers[3].group.position.y - 0.5) {
          d.mat.color.setHex(0x6b9bd2); // L4 Full Attn Blue
        } else {
          d.mat.color.setHex(0xdfb06e); // LM Head / MTP Gold
        }
        d.mat.opacity = Math.sin(t * Math.PI) * 0.85;
      });

      // Move active Tensor Packet cleanly to the currently inspected stage
      const targetPacket = getStagePacketTarget(curStage);
      activePacket.position.lerp(targetPacket, 0.14);
      packetHalo.lookAt(camera.position);

      controls.update();
      renderer.render(scene, camera);

      // Project crisp HTML labels directly to 2D screen coordinates (zero React re-renders!)
      const width = container.clientWidth;
      const height = container.clientHeight;

      Object.entries(labelWorldResolvers).forEach(([id, getPos]) => {
        const el = labelNodesRef.current[id];
        if (!el) return;
        projVec.copy(getPos()).multiplyScalar(root.scale.x);
        projVec.project(camera);
        if (projVec.z > 1) {
          el.style.opacity = '0';
          return;
        }
        const sx = (projVec.x * 0.5 + 0.5) * width;
        const sy = (-projVec.y * 0.5 + 0.5) * height;
        el.style.opacity = '1';
        el.style.transform = `translate3d(${sx}px, ${sy}px, 0) translate(-50%, -50%)`;
      });

      // Project active live Tensor Shape Pill right beside the glowing packet (flip below when near top HUD!)
      const pEl = packetBadgeRef.current;
      if (pEl) {
        projVec.copy(activePacket.position).multiplyScalar(root.scale.x);
        projVec.project(camera);
        const sx = (projVec.x * 0.5 + 0.5) * width;
        const sy = (-projVec.y * 0.5 + 0.5) * height;
        if (sy < 115) {
          pEl.style.transform = `translate3d(${sx}px, ${sy + 18}px, 0) translate(-50%, 0%)`;
        } else {
          pEl.style.transform = `translate3d(${sx}px, ${sy - 20}px, 0) translate(-50%, -100%)`;
        }
      }
    };

    animate();

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  const currentStageObj =
    QWEN35_STAGES.find((s) => s.id === activeStage) ?? QWEN35_STAGES[0];

  if (webglError) {
    return (
      <div className="h-[520px] flex items-center justify-center text-center p-8 text-[#9399A2] text-[13px]">
        当前浏览器环境暂不支持 WebGL 3D 渲染。
      </div>
    );
  }

  return (
    <div className="relative w-full h-[520px] sm:h-[580px] overflow-hidden select-none">
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(circle at 52% 48%, rgba(108, 184, 148, 0.06) 0%, rgba(107, 155, 210, 0.05) 40%, rgba(8, 9, 10, 0) 75%)',
        }}
      />

      {/* WebGL Canvas */}
      <div ref={containerRef} className="w-full h-full" />

      {/* 3D-Projected Semantic Architecture Labels */}
      <div className="absolute inset-0 pointer-events-none overflow-hidden">
        {labelSpecs.map((lbl) => {
          const isSelected = lbl.stageId === activeStage;
          return (
            <button
              key={lbl.id}
              ref={(el) => {
                labelNodesRef.current[lbl.id] = el;
              }}
              type="button"
              onClick={() => onSelectStage(lbl.stageId)}
              className={`pointer-events-auto absolute top-0 left-0 px-2 py-1 rounded-md backdrop-blur-md border text-left transition-colors cursor-pointer ${
                isSelected
                  ? 'bg-[#12161E]/95 border-white/35 shadow-[0_0_16px_rgba(0,0,0,0.75)] z-20'
                  : 'bg-[#08090A]/82 border-white/[0.11] hover:border-white/25 z-10'
              }`}
            >
              <div className="flex items-center gap-1.5 whitespace-nowrap">
                <span
                  className="w-1.5 h-1.5 rounded-full shrink-0"
                  style={{ backgroundColor: lbl.accent }}
                />
                <span className="text-[10.5px] font-medium text-[#F4F1EA]">
                  {lbl.title}
                </span>
              </div>
              <div
                className="font-mono text-[9.5px] whitespace-nowrap mt-0.5"
                style={{ color: isSelected ? lbl.accent : '#9399A2' }}
              >
                {lbl.shape}
              </div>
            </button>
          );
        })}

        {/* Floating Live Tensor Shape Pill Riding Above the Active Packet */}
        <div
          ref={packetBadgeRef}
          className="absolute top-0 left-0 z-30 pointer-events-none px-2.5 py-1 rounded-full bg-[#D97757] text-[#08090A] font-mono text-[10px] font-semibold whitespace-nowrap shadow-[0_6px_20px_rgba(217,119,87,0.45)]"
        >
          ↓ {currentStageObj.flowShape}
        </div>
      </div>

      {/* Top-Left Legend Strip */}
      <div className="absolute top-3.5 left-3.5 pointer-events-none flex flex-wrap items-center gap-2">
        <span className="px-2.5 py-1 rounded-md bg-[#08090A]/85 border border-white/[0.08] font-mono text-[10px] text-[#F4F1EA]">
          ↓ 数据流向：Top (Embedding) → 15×(3:1) → Bottom (LM Head / MTP)
        </span>
      </div>

      {/* Bottom-Left Controls Hint */}
      <div className="absolute bottom-3 left-3.5 pointer-events-none font-mono text-[10px] text-[#5E6570]">
        拖拽旋转 · 滚轮缩放 · 点击 3D 模块或标签追踪各步张量形状（当前 KV 对比：{contextMode}）
      </div>
    </div>
  );
}
