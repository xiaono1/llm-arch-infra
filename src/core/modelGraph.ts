export type NodeKind =
  | 'io' // Tensor input / output wireframe box
  | 'thin' // Norm / Gate / Activation wafer
  | 'slab' // Linear / Attention / DeltaNet / MoE dimensional slab
  | 'op' // Residual Add (+), Gate Mul (⊙), Concat (⊕) icosahedron sphere
  | 'group'; // Collapsed repeating module block (double-click to expand)

export type EdgeKind = 'data' | 'residual' | 'feedback' | 'reuse';

export type ExpandLevel = 1 | 2 | 3;

export interface GraphNode {
  id: string;
  name: string;
  shortLabel?: string;
  opSymbol?: string; // For kind === 'op': '+', '⊙', '⊕'
  kind: NodeKind;
  color: string;
  /** Which hierarchy group owns this node (optional, draws translucent GroupFrame around visible members) */
  groupId?: string;
  /** Visible at which expansion levels */
  levels: ExpandLevel[];
  /** Deterministic Top-to-Bottom 3D coordinates per level (or default) */
  pos: Partial<Record<ExpandLevel, [number, number, number]>>;
  /** Physical 3D block dimensions [w, h, d] scaled proportionally to tensor/op type */
  size: [number, number, number];
  /** Verified tensor shapes */
  inShape: string;
  outShape: string;
  /** Parameter count text & share */
  params: string;
  paramShare: string;
  /** Matching PyTorch forward() line number (1-indexed) */
  codeLine: number;
  /** Formula / configuration summary */
  formula: string;
  /** AI Infra co-design note */
  infraNote: string;
  /** Optional double-click target level */
  doubleClickLevel?: ExpandLevel;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  kind: EdgeKind;
  levels: ExpandLevel[];
  /** Optional control point offset [dx, dy, dz] to route residual arcs cleanly without crossing blocks */
  curveOffset?: [number, number, number];
  label?: string;
}

export interface GroupFrameDef {
  id: string;
  title: string;
  subtitle: string;
  color: string;
  levels: ExpandLevel[];
  padding?: [number, number]; // [padX, padY]
  zOffset?: number;
}

export interface TensorJourneyStop {
  nodeId: string;
  label: string;
  shape: string;
  changedDim?: string; // Highlighted dimension that changed at this step
  levelHint: ExpandLevel;
  accent: string;
}

export interface ModelAtlasSpec {
  id: string;
  name: string;
  subtitle: string;
  totalParams: string;
  activeParams: string;
  codeLines: string[];
  nodes: GraphNode[];
  edges: GraphEdge[];
  groups: GroupFrameDef[];
  journey: TensorJourneyStop[];
}
