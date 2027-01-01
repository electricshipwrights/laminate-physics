export interface BrickEntry {
  name: string;
  url: string;
  bytes_gz: number;
  dims: [number, number, number];
  spacing_mm: number;
  active_blocks: number;
}

export interface SpeedSweepPoint {
  speedMps: number;
  fn: number;
  rwN: number;
  rfN: number;
  rtN: number;
  peKw: number;
  sinkMm: number;
  trimDeg: number;
  dryPct: number;
}

export interface RudderPolarPoint {
  helmDeg: number;
  fyN: number;
  fxN: number;
  mzNm: number;
  cl: number;
  cd: number;
}

export interface HydroCase {
  id: string;
  title: string;
  shortTitle: string;
  category: string;
  categoryLabel: string;
  solver: string;
  kind: "steady" | "transient";
  brickId: string;
  brickUrl: string;
  traceUrl: string;
  bytesGz: number;
  solveWallS: number;
  optWallS?: number;
  optLabel?: string;
  simLabel?: string;
  simDurationS?: number;
  tankWidthM?: number;
  runtimeNote?: string;
  readoutKind?: string;
  defaultShowWater?: boolean;
  defaultWaveScale?: number;
  defaultPlotSeries?: "angles" | "translation" | "forces";
  defaultCamera?: {
    azimuthDeg?: number;
    elevationDeg?: number;
    distanceScale?: number;
    cameraMode?: string;
    panOffset?: [number, number, number];
  };
  cameraAnchor?: {
    center: [number, number, number];
    scale: number;
  };
  summary: string;
  reproCommand: string;
  metrics: { label: string; value: string }[];
  tableRow: {
    geometry: string;
    regime: string;
    keyResult: string;
    grid: string;
  };
  wakeFx?: Record<string, any>;
  envMotion?: Record<string, any>;
  propwash?: {
    rudder?: {
      helmDeg?: number;
      polar?: RudderPolarPoint[];
      [key: string]: any;
    };
    [key: string]: any;
  };
  volParams?: Record<string, any>;
  vortexRibbons?: Record<string, any>;
  speedSweep?: {
    defaultSpeedMps: number;
    points: SpeedSweepPoint[];
  };
  compareWith?: string;
  compareLabel?: string;
}

export interface ResultsManifest {
  version: number;
  generatedBy: string;
  backend: string;
  bricks: Record<string, BrickEntry>;
  cases: HydroCase[];
}

export interface SpeedSweepEval {
  speedMps: number;
  knots: number;
  fn: number;
  rwN: number;
  rfN: number;
  rtN: number;
  peKw: number;
  sinkMm: number;
  trimDeg: number;
  dryPct: number;
}

export interface RudderPolarEval {
  helmDeg: number;
  fyN: number;
  fxN: number;
  mzNm: number;
  cl: number;
  cd: number;
}

export interface TraceSeriesData {
  caseId: string;
  kind: "steady" | "transient";
  isSpeedSweep: boolean;
  readoutKind?: string;
  frameCount: number;
  t0: number;
  duration: number;
  t: number[];
  heaveMm: number[];
  surgeMm: number[];
  swayMm: number[];
  rollDeg: number[];
  pitchDeg: number[];
  yawDeg: number[];
  fxN: number[];
  fzN: number[];
  hasHoriz: boolean;
  hasYaw: boolean;
  hasForces: boolean;
  speedSweep?: {
    defaultSpeedMps: number;
    points: SpeedSweepPoint[];
  };
  rudderPolar?: RudderPolarPoint[];
}

export interface CameraState {
  azimuthDeg: number;
  elevationDeg: number;
  distanceScale: number;
  panOffset: [number, number, number];
  cameraMode: string;
}

export interface TransportSnapshot {
  activeCaseId: string;
  kind: "steady" | "transient";
  isSpeedSweep: boolean;
  playing: boolean;
  steadyMotion: boolean;
  simTime: number;
  t0: number;
  duration: number;
  frameCount: number;
  frameIdx: number;
  playbackSpeed: number;
  interpolate: boolean;
  syncLocked: boolean;
  wakeSpeedMps: number;
  helmDeg: number;
}

export interface InitialUrlParams {
  caseId?: string;
  split?: boolean;
  paused?: boolean;
  mode?: "shaded" | "cutaway" | "cutcell" | "zebra" | "diag";
  quality?: "auto" | "0.65" | "1" | "2";
}
