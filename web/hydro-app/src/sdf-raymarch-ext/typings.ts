/** Ambient TypeScript declaration fragment for the `sdfRaymarch` API extension. */
export const SDF_RAYMARCH_TYPINGS = `
declare module "@morphable/sdk" {
  export interface SdfBrickEntry {
    name: string;
    url: string;
    bytes_gz: number;
    dims: [number, number, number];
    spacing_mm: number;
    active_blocks: number;
  }

  export interface SdfSpeedSweepPoint {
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

  export interface SdfRudderPolarPoint {
    helmDeg: number;
    fyN: number;
    fxN: number;
    mzNm: number;
    cl: number;
    cd: number;
  }

  export interface SdfHydroCase {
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
    summary: string;
    reproCommand: string;
    metrics: { label: string; value: string }[];
    tableRow: {
      geometry: string;
      regime: string;
      keyResult: string;
      grid: string;
    };
    speedSweep?: {
      defaultSpeedMps: number;
      points: SdfSpeedSweepPoint[];
    };
    propwash?: {
      rudder?: {
        helmDeg?: number;
        polar?: SdfRudderPolarPoint[];
      };
    };
    compareWith?: string;
    compareLabel?: string;
  }

  export interface SdfResultsManifest {
    version: number;
    generatedBy: string;
    backend: string;
    bricks: Record<string, SdfBrickEntry>;
    cases: SdfHydroCase[];
  }

  export interface SdfSpeedSweepEval {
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

  export interface SdfRudderPolarEval {
    helmDeg: number;
    fyN: number;
    fxN: number;
    mzNm: number;
    cl: number;
    cd: number;
  }

  export interface SdfTraceSeries {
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
      points: SdfSpeedSweepPoint[];
    };
    rudderPolar?: SdfRudderPolarPoint[];
  }

  export interface SdfTransportSnapshot {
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

  export interface SdfViewportNode extends NodeCommon {
    type: "sdfViewport";
    id: string;
    caseId: string;
    role?: "primary" | "partner";
    mode?: "shaded" | "cutaway" | "cutcell" | "zebra" | "diag";
    quality?: "auto" | "0.65" | "1" | "2";
    showWater?: boolean;
    showFlowFx?: boolean;
    showEnv?: boolean;
    showLines?: boolean;
    showFloor?: boolean;
    waveAmpScale?: number;
    wakeSpeedMps?: number;
    helmDeg?: number;
    sliceAxis?: "x" | "y" | "z";
    sliceFrac?: number;
    dxCutcell?: number;
    title?: string;
    toolbar?: UINode[];
  }

  export interface SdfRaymarchApi {
    /** Fetches and caches results-data/manifest.json on the host. */
    manifest(): Promise<SdfResultsManifest>;
    /** Returns a single case and its SDF brick metadata. */
    caseInfo(caseId: string): Promise<SdfHydroCase & { brick: SdfBrickEntry | null }>;
    /** Extracts compact 6-DOF, force, speed-sweep, and rudder-polar series for charts. */
    traceSeries(caseId: string): Promise<SdfTraceSeries>;
    /** Linearly interpolates steady speed-sweep drag, power, squat, trim, and dry transom. */
    evalSpeedSweep(caseId: string, speedMps: number): Promise<SdfSpeedSweepEval | null>;
    /** Linearly interpolates 3D k-omega SST CFD rudder forces at helmDeg (-30..+30). */
    evalRudderPolar(caseId: string, helmDeg: number): Promise<SdfRudderPolarEval | null>;
    /** Reads the live shared transport and A/B sync state. */
    getTransport(): Promise<SdfTransportSnapshot>;
    /** Updates playback, scrubbing, steady motion, or A/B camera/time sync lock. */
    setTransport(patch: {
      playing?: boolean;
      steadyMotion?: boolean;
      simTime?: number;
      playbackSpeed?: number;
      interpolate?: boolean;
      syncLocked?: boolean;
      wakeSpeedMps?: number;
      helmDeg?: number;
    }): Promise<SdfTransportSnapshot>;
    /** Steps a transient trace forward (+1) or backward (-1) by one CFD snapshot. */
    stepFrame(delta: number): Promise<SdfTransportSnapshot>;
    /** Applies a synchronized camera preset (or resets to the case default). */
    setCameraPreset(preset: {
      reset?: boolean;
      caseId?: string;
      azimuthDeg?: number;
      elevationDeg?: number;
      distanceScale?: number;
      panOffset?: [number, number, number];
    }): Promise<void>;
    /** Subscribes to live transport updates (throttled ~12 Hz during playback). */
    onTransportChange(cb: (snap: SdfTransportSnapshot) => void): Promise<Disposable>;
    /** Captures a high-resolution SSAA PNG from an open sdfViewport and downloads it. */
    capturePng(opts?: { viewportId?: string; ssaa?: number; download?: boolean }): Promise<{
      caseId: string;
      width: number;
      height: number;
      downloaded: boolean;
    }>;
    /** Copies text (e.g. a lamx repro command) to the system clipboard. */
    copyText(text: string): Promise<boolean>;
    /** Reads initial deep-link query params (?case=..., ?split=1, ?mode=...). */
    initialUrlParams(): Promise<{
      caseId?: string;
      split?: boolean;
      paused?: boolean;
      mode?: "shaded" | "cutaway" | "cutcell" | "zebra" | "diag";
      quality?: "auto" | "0.65" | "1" | "2";
    }>;
    /** Updates browser query params (?case=..., ?split=...) without reloading. */
    setUrlState(opts: { caseId?: string; split?: boolean }): Promise<void>;
  }

  interface MorphExtensions {
    sdfRaymarch: SdfRaymarchApi;
  }

  interface ExtensionNodes {
    sdfViewport: SdfViewportNode;
  }
}
`;
