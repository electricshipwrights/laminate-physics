import { loadBrickFromUrl } from "@sdf-raymarch/sdf_brick.js";
import { loadTraceFromUrl, sampleTraceAtTime, traceDuration } from "@sdf-raymarch/trace_6dof.js";
import type {
  BrickEntry,
  CameraState,
  HydroCase,
  InitialUrlParams,
  ResultsManifest,
  RudderPolarEval,
  SpeedSweepEval,
  SpeedSweepPoint,
  TraceSeriesData,
  TransportSnapshot,
} from "./types";

export interface RegisteredViewport {
  viewportId: string;
  role: "primary" | "partner";
  caseId: string;
  renderFrame: (markSettled?: boolean) => void;
  capturePng: (ssaa?: number) => Promise<{ dataUrl: string; width: number; height: number }>;
  applyLocalCamera?: (cam: CameraState) => void;
}

export function fmtSolveTime(sec: number | undefined): string {
  if (typeof sec !== "number" || !Number.isFinite(sec) || sec <= 0) return "—";
  if (sec < 1.0) return `${Math.round(sec * 1000)} ms`;
  if (sec < 10.0) return `${sec.toFixed(2)} s`;
  return `${sec.toFixed(1)} s`;
}

export function fmtBytes(bytes: number | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes)) return "—";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export function isSpeedSweepCase(c: HydroCase | null | undefined): boolean {
  return Boolean(c?.speedSweep && Array.isArray(c.speedSweep.points) && c.speedSweep.points.length >= 2);
}

/**
 * Host runtime for the `sdfRaymarch` API extension:
 * - Caches `results-data/manifest.json`, gzipped Format-v2 SDF bricks, and 6-DOF/wave/volume traces.
 * - Owns the shared 60 fps animation ticker & A/B sync bus (camera, simTime, wakeSpeed, helm, steadyMotion)
 *   imperatively outside React state so docked WebGL2 viewports animate and orbit smoothly.
 */
export class SdfRaymarchRuntime {
  private manifestPromise: Promise<ResultsManifest> | null = null;
  private manifestData: ResultsManifest | null = null;
  private brickCache = new Map<string, Promise<any>>();
  private traceCache = new Map<string, Promise<any>>();
  private seriesCache = new Map<string, Promise<TraceSeriesData>>();

  // Registered mounted viewports (keyed by instanceId:viewportId)
  private viewports = new Map<string, RegisteredViewport>();
  private transportListeners = new Set<(snap: TransportSnapshot) => void>();
  private cameraListeners = new Set<(cam: CameraState) => void>();

  // Shared live state (mutated imperatively at 60 fps)
  public activeCaseId = "nootka-hullwave";
  public playing = true;
  public steadyMotion = true;
  public simTime = 0.0;
  public t0 = 0.0;
  public duration = 0.0;
  public frameCount = 1;
  public playbackSpeed = 1.0;
  public interpolate = true;
  public syncLocked = true;
  public wakeSpeedMps = 7.0;
  public helmDeg = 18.0;
  public envTravelDist = 0.0;
  public showEnvAny = true;

  public camera: CameraState = {
    azimuthDeg: -130,
    elevationDeg: 20,
    distanceScale: 1.45,
    panOffset: [0, 0, 0],
    cameraMode: "rest",
  };

  private rafId: number | null = null;
  private lastFrameMs = 0;
  private lastNotifyMs = 0;
  private initialParams: InitialUrlParams;

  constructor() {
    this.initialParams = this.parseInitialUrlParams();
    if (this.initialParams.paused) {
      this.playing = false;
      this.steadyMotion = false;
    }
  }

  private parseInitialUrlParams(): InitialUrlParams {
    if (typeof window === "undefined") return {};
    const q = new URLSearchParams(window.location.search);
    const out: InitialUrlParams = {};
    const caseId = q.get("case");
    if (caseId) out.caseId = caseId;
    if (q.get("split") === "1") out.split = true;
    if (q.get("paused") === "1") out.paused = true;
    const mode = q.get("mode");
    if (mode && ["shaded", "cutaway", "cutcell", "zebra", "diag"].includes(mode)) {
      out.mode = mode as InitialUrlParams["mode"];
    }
    const quality = q.get("quality");
    if (quality && ["auto", "0.65", "1", "2"].includes(quality)) {
      out.quality = quality as InitialUrlParams["quality"];
    }
    return out;
  }

  getInitialUrlParams(): InitialUrlParams {
    return { ...this.initialParams };
  }

  setUrlState(opts: { caseId?: string; split?: boolean }): void {
    if (typeof window === "undefined") return;
    try {
      const u = new URL(window.location.href);
      if (opts.caseId) u.searchParams.set("case", opts.caseId);
      if (opts.split !== undefined) {
        if (opts.split) u.searchParams.set("split", "1");
        else u.searchParams.delete("split");
      }
      window.history.replaceState(null, "", u.toString());
    } catch {
      // Ignore in non-standard history environments
    }
  }

  async loadManifest(): Promise<ResultsManifest> {
    if (this.manifestData) return this.manifestData;
    if (!this.manifestPromise) {
      this.manifestPromise = fetch("./results-data/manifest.json")
        .then(async (res) => {
          if (!res.ok) throw new Error(`Failed to load results-data/manifest.json (${res.status})`);
          const data = (await res.json()) as ResultsManifest;
          this.manifestData = data;
          return data;
        })
        .catch((err) => {
          this.manifestPromise = null;
          throw err;
        });
    }
    return this.manifestPromise;
  }

  getManifestSync(): ResultsManifest | null {
    return this.manifestData;
  }

  async getCase(caseId: string): Promise<HydroCase & { brick: BrickEntry | null }> {
    const m = await this.loadManifest();
    const c = m.cases.find((x) => x.id === caseId) ?? m.cases[0];
    if (!c) throw new Error(`Unknown case "${caseId}"`);
    return { ...c, brick: m.bricks[c.brickId] ?? null };
  }

  getCaseSync(caseId: string): HydroCase | null {
    return this.manifestData?.cases.find((x) => x.id === caseId) ?? null;
  }

  private resolveDataUrl(rel: string): string {
    if (/^https?:\/\//i.test(rel) || rel.startsWith("/") || rel.startsWith("./")) return rel;
    return `./${rel}`;
  }

  async loadBrick(caseId: string): Promise<any> {
    const c = await this.getCase(caseId);
    const url = this.resolveDataUrl(c.brickUrl);
    if (!this.brickCache.has(url)) {
      this.brickCache.set(
        url,
        loadBrickFromUrl(url, c.brickId).catch((err) => {
          this.brickCache.delete(url);
          throw err;
        }),
      );
    }
    return this.brickCache.get(url)!;
  }

  async loadTrace(caseId: string): Promise<any> {
    const m = await this.loadManifest();
    const c = await this.getCase(caseId);
    const base = this.resolveDataUrl(c.traceUrl);
    const url = m.version && !base.includes("?") ? `${base}?v=${m.version}` : base;
    if (!this.traceCache.has(url)) {
      this.traceCache.set(
        url,
        loadTraceFromUrl(url).catch((err) => {
          this.traceCache.delete(url);
          throw err;
        }),
      );
    }
    return this.traceCache.get(url)!;
  }

  async getTraceSeries(caseId: string): Promise<TraceSeriesData> {
    if (this.seriesCache.has(caseId)) return this.seriesCache.get(caseId)!;
    const p = (async (): Promise<TraceSeriesData> => {
      const c = await this.getCase(caseId);
      const trace = await this.loadTrace(caseId);
      const frames: any[] = trace.frames ?? [];
      const p0 = frames[0]?.pivot ?? [0, 0, 0];
      const t: number[] = [];
      const heaveMm: number[] = [];
      const surgeMm: number[] = [];
      const swayMm: number[] = [];
      const rollDeg: number[] = [];
      const pitchDeg: number[] = [];
      const yawDeg: number[] = [];
      const fxN: number[] = [];
      const fzN: number[] = [];
      let hasHoriz = false;
      let hasYaw = false;
      let hasForces = false;

      for (const f of frames) {
        t.push(Number(f.t_s ?? 0));
        const dx = (f.cg?.[0] ?? 0) - p0[0];
        const dy = (f.cg?.[1] ?? 0) - p0[1];
        const dz = (f.cg?.[2] ?? 0) - p0[2];
        if (Math.abs(dx) > 1e-3 || Math.abs(dy) > 1e-3) hasHoriz = true;
        surgeMm.push(Number((dx * 1000).toFixed(2)));
        swayMm.push(Number((dy * 1000).toFixed(2)));
        heaveMm.push(Number((dz * 1000).toFixed(2)));
        const r = Number(f.rpyDeg?.[0] ?? 0);
        const pt = Number(f.rpyDeg?.[1] ?? 0);
        const yw = Number(f.rpyDeg?.[2] ?? 0);
        if (Math.abs(yw) > 0.05) hasYaw = true;
        rollDeg.push(Number(r.toFixed(3)));
        pitchDeg.push(Number(pt.toFixed(3)));
        yawDeg.push(Number(yw.toFixed(3)));
        if (f.fx_n != null || f.fz_n != null) hasForces = true;
        fxN.push(Number((f.fx_n ?? 0).toFixed(2)));
        fzN.push(Number((f.fz_n ?? 0).toFixed(2)));
      }

      return {
        caseId: c.id,
        kind: c.kind,
        isSpeedSweep: isSpeedSweepCase(c),
        readoutKind: c.readoutKind,
        frameCount: frames.length,
        t0: frames[0]?.t_s ?? 0,
        duration: traceDuration(trace),
        t,
        heaveMm,
        surgeMm,
        swayMm,
        rollDeg,
        pitchDeg,
        yawDeg,
        fxN,
        fzN,
        hasHoriz,
        hasYaw,
        hasForces,
        speedSweep: c.speedSweep,
        rudderPolar: c.propwash?.rudder?.polar,
      };
    })().catch((err) => {
      this.seriesCache.delete(caseId);
      throw err;
    });
    this.seriesCache.set(caseId, p);
    return p;
  }

  evalSpeedSweepForCase(c: HydroCase | null | undefined, speedMps: number): SpeedSweepEval | null {
    const pts = c?.speedSweep?.points;
    if (!Array.isArray(pts) || pts.length === 0) return null;
    const u = Math.max(pts[0].speedMps, Math.min(pts[pts.length - 1].speedMps, speedMps));
    let lo = pts[0];
    let hi = pts[pts.length - 1];
    for (let i = 0; i < pts.length - 1; i++) {
      if (u >= pts[i].speedMps && u <= pts[i + 1].speedMps) {
        lo = pts[i];
        hi = pts[i + 1];
        break;
      }
    }
    const span = Math.max(hi.speedMps - lo.speedMps, 1e-6);
    const t = Math.max(0, Math.min(1, (u - lo.speedMps) / span));
    const lerp = (k: keyof SpeedSweepPoint) => (lo[k] ?? 0) + t * ((hi[k] ?? 0) - (lo[k] ?? 0));
    return {
      speedMps: u,
      knots: u * 1.943844,
      fn: lerp("fn"),
      rwN: lerp("rwN"),
      rfN: lerp("rfN"),
      rtN: lerp("rtN"),
      peKw: lerp("peKw"),
      sinkMm: lerp("sinkMm"),
      trimDeg: lerp("trimDeg"),
      dryPct: lerp("dryPct"),
    };
  }

  evalRudderPolarForCase(c: HydroCase | null | undefined, helmDeg: number): RudderPolarEval | null {
    const polar = c?.propwash?.rudder?.polar;
    if (!Array.isArray(polar) || polar.length === 0) return null;
    const sign = helmDeg < 0 ? -1 : 1;
    const a = Math.abs(helmDeg);
    let lo = polar[0];
    let hi = polar[polar.length - 1];
    for (let i = 0; i < polar.length - 1; i++) {
      if (a >= polar[i].helmDeg && a <= polar[i + 1].helmDeg) {
        lo = polar[i];
        hi = polar[i + 1];
        break;
      }
    }
    const span = Math.max(hi.helmDeg - lo.helmDeg, 1e-6);
    const t = Math.max(0, Math.min(1, (a - lo.helmDeg) / span));
    const lerp = (k: "fyN" | "fxN" | "mzNm" | "cl" | "cd") =>
      (lo[k] ?? 0) + t * ((hi[k] ?? 0) - (lo[k] ?? 0));
    return {
      helmDeg,
      fyN: sign * lerp("fyN"),
      fxN: Math.max(0, lerp("fxN")),
      mzNm: sign * lerp("mzNm"),
      cl: sign * lerp("cl"),
      cd: Math.max(0, lerp("cd")),
    };
  }

  // ---- Shared Sync Bus & Primary Case Tracking ----

  syncPrimaryCaseLoaded(c: HydroCase, trace: any, preserveViewAndTime: boolean): void {
    const prevCase = this.getCaseSync(this.activeCaseId);
    const isPairedFlip = Boolean(
      prevCase &&
        prevCase.id !== c.id &&
        (prevCase.compareWith === c.id || c.compareWith === prevCase.id),
    );
    const keepView = preserveViewAndTime || isPairedFlip;

    this.activeCaseId = c.id;
    const isSweep = isSpeedSweepCase(c);
    const frames = trace?.frames ?? [];
    this.frameCount = frames.length;
    this.t0 = frames[0]?.t_s ?? 0;
    this.duration = traceDuration(trace);

    if (!keepView) {
      const cam = c.defaultCamera ?? {};
      this.camera = {
        azimuthDeg: cam.azimuthDeg ?? -132,
        elevationDeg: cam.elevationDeg ?? 24,
        distanceScale: cam.distanceScale ?? 1.65,
        panOffset: Array.isArray(cam.panOffset) ? [...cam.panOffset] : [0, 0, 0],
        cameraMode: cam.cameraMode ?? "rest",
      };
      this.notifyCamera();
    }

    if (isSweep) {
      this.simTime = this.t0;
    } else if (frames.length > 1) {
      if (keepView) {
        this.simTime = Math.max(this.t0, Math.min(this.t0 + this.duration, this.simTime));
      } else if (this.initialParams.paused) {
        this.simTime = frames[Math.floor(frames.length * 0.65)]?.t_s ?? this.t0;
      } else {
        this.simTime = this.t0;
      }
    } else {
      this.simTime = this.t0;
    }

    this.notifyTransport(true);
    this.ensureTicker();
  }

  setSharedCamera(patch: Partial<CameraState>, broadcast = true): void {
    this.camera = {
      ...this.camera,
      ...patch,
      panOffset: patch.panOffset ? [...patch.panOffset] : this.camera.panOffset,
    };
    if (broadcast) {
      this.notifyCamera();
      this.requestAllRenders(false);
    }
  }

  resetCameraForCase(caseId?: string): void {
    const c = this.getCaseSync(caseId ?? this.activeCaseId);
    const cam = c?.defaultCamera ?? {};
    this.setSharedCamera({
      azimuthDeg: cam.azimuthDeg ?? -132,
      elevationDeg: cam.elevationDeg ?? 24,
      distanceScale: cam.distanceScale ?? 1.65,
      panOffset: Array.isArray(cam.panOffset) ? [...cam.panOffset] : [0, 0, 0],
      cameraMode: cam.cameraMode ?? "rest",
    });
  }

  getTransportSnapshot(): TransportSnapshot {
    const c = this.getCaseSync(this.activeCaseId);
    const isSweep = isSpeedSweepCase(c);
    let frameIdx = 0;
    if (this.frameCount > 1 && this.duration > 1e-6) {
      const frac = Math.max(0, Math.min(1, (this.simTime - this.t0) / this.duration));
      frameIdx = Math.round(frac * (this.frameCount - 1));
    }
    return {
      activeCaseId: this.activeCaseId,
      kind: c?.kind ?? "steady",
      isSpeedSweep: isSweep,
      playing: this.playing,
      steadyMotion: this.steadyMotion,
      simTime: this.simTime,
      t0: this.t0,
      duration: this.duration,
      frameCount: this.frameCount,
      frameIdx,
      playbackSpeed: this.playbackSpeed,
      interpolate: this.interpolate,
      syncLocked: this.syncLocked,
      wakeSpeedMps: this.wakeSpeedMps,
      helmDeg: this.helmDeg,
    };
  }

  setTransport(patch: Partial<{
    playing: boolean;
    steadyMotion: boolean;
    simTime: number;
    playbackSpeed: number;
    interpolate: boolean;
    syncLocked: boolean;
    wakeSpeedMps: number;
    helmDeg: number;
  }>): TransportSnapshot {
    if (patch.playing !== undefined) this.playing = patch.playing;
    if (patch.steadyMotion !== undefined) this.steadyMotion = patch.steadyMotion;
    if (patch.simTime !== undefined && Number.isFinite(patch.simTime)) {
      this.simTime = Math.max(this.t0, Math.min(this.t0 + Math.max(this.duration, 0), patch.simTime));
    }
    if (patch.playbackSpeed !== undefined && Number.isFinite(patch.playbackSpeed)) {
      this.playbackSpeed = Math.max(0.1, Math.min(4.0, patch.playbackSpeed));
    }
    if (patch.interpolate !== undefined) this.interpolate = patch.interpolate;
    if (patch.syncLocked !== undefined) this.syncLocked = patch.syncLocked;
    if (patch.wakeSpeedMps !== undefined && Number.isFinite(patch.wakeSpeedMps)) {
      this.wakeSpeedMps = patch.wakeSpeedMps;
    }
    if (patch.helmDeg !== undefined && Number.isFinite(patch.helmDeg)) {
      this.helmDeg = patch.helmDeg;
    }
    this.notifyTransport(true);
    this.requestAllRenders(false);
    this.ensureTicker();
    return this.getTransportSnapshot();
  }

  async stepFrame(delta: number): Promise<TransportSnapshot> {
    const c = this.getCaseSync(this.activeCaseId);
    if (!c || isSpeedSweepCase(c)) return this.getTransportSnapshot();
    const trace = await this.loadTrace(c.id);
    const frames: any[] = trace.frames ?? [];
    if (frames.length <= 1) return this.getTransportSnapshot();
    this.playing = false;
    const sample = sampleTraceAtTime(trace, this.simTime, { interpolate: false });
    const nextIdx = (sample.frameIdx + delta + frames.length) % frames.length;
    this.simTime = frames[nextIdx].t_s;
    this.notifyTransport(true);
    this.requestAllRenders(false);
    return this.getTransportSnapshot();
  }

  registerViewport(key: string, vp: RegisteredViewport): () => void {
    this.viewports.set(key, vp);
    this.ensureTicker();
    return () => {
      this.viewports.delete(key);
      if (this.viewports.size === 0 && this.rafId !== null) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
    };
  }

  listOpenViewports(): { key: string; viewportId: string; role: string; caseId: string }[] {
    return [...this.viewports.entries()].map(([key, v]) => ({
      key,
      viewportId: v.viewportId,
      role: v.role,
      caseId: v.caseId,
    }));
  }

  subscribeTransport(cb: (snap: TransportSnapshot) => void): () => void {
    this.transportListeners.add(cb);
    return () => this.transportListeners.delete(cb);
  }

  subscribeCamera(cb: (cam: CameraState) => void): () => void {
    this.cameraListeners.add(cb);
    return () => this.cameraListeners.delete(cb);
  }

  private notifyCamera(): void {
    const copy: CameraState = {
      ...this.camera,
      panOffset: [...this.camera.panOffset],
    };
    for (const cb of this.cameraListeners) {
      try {
        cb(copy);
      } catch {
        // ignore listener errors
      }
    }
  }

  private notifyTransport(force = false): void {
    const now = performance.now();
    if (!force && now - this.lastNotifyMs < 75) return;
    this.lastNotifyMs = now;
    const snap = this.getTransportSnapshot();
    for (const cb of this.transportListeners) {
      try {
        cb(snap);
      } catch {
        // ignore listener errors
      }
    }
  }

  requestAllRenders(markSettled = false): void {
    for (const vp of this.viewports.values()) {
      vp.renderFrame(markSettled);
    }
  }

  isAnimating(): boolean {
    if (this.viewports.size === 0) return false;
    const c = this.getCaseSync(this.activeCaseId);
    if (isSpeedSweepCase(c)) return this.steadyMotion && this.showEnvAny;
    return this.playing && this.frameCount > 1;
  }

  private ensureTicker(): void {
    if (typeof window === "undefined") return;
    if (this.rafId !== null) return;
    if (this.viewports.size === 0) return;
    this.lastFrameMs = performance.now();
    const tick = (nowMs: number) => {
      const dt = Math.min(0.05, Math.max(0.0, (nowMs - this.lastFrameMs) / 1000));
      this.lastFrameMs = nowMs;

      if (this.viewports.size === 0) {
        this.rafId = null;
        return;
      }

      const c = this.getCaseSync(this.activeCaseId);
      const isSweep = isSpeedSweepCase(c);
      let advanced = false;

      if (isSweep) {
        if (this.steadyMotion && this.showEnvAny) {
          this.envTravelDist += dt * Math.max(this.wakeSpeedMps, 0.1);
          advanced = true;
        }
      } else if (this.playing && this.frameCount > 1 && this.duration > 1e-6) {
        this.simTime += dt * this.playbackSpeed;
        if (this.simTime > this.t0 + this.duration) {
          this.simTime = this.t0 + ((this.simTime - this.t0) % this.duration);
        }
        advanced = true;
        this.notifyTransport(false);
      }

      if (advanced) {
        for (const vp of this.viewports.values()) {
          vp.renderFrame(false);
        }
      }

      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  async capturePng(opts: { viewportId?: string; ssaa?: number; download?: boolean } = {}): Promise<{
    caseId: string;
    width: number;
    height: number;
    downloaded: boolean;
  }> {
    let target: RegisteredViewport | undefined;
    if (opts.viewportId) {
      for (const vp of this.viewports.values()) {
        if (vp.viewportId === opts.viewportId) {
          target = vp;
          break;
        }
      }
    }
    if (!target) {
      for (const vp of this.viewports.values()) {
        if (vp.role === "primary") {
          target = vp;
          break;
        }
      }
    }
    if (!target) target = this.viewports.values().next().value;
    if (!target) throw new Error("No open SDF viewport to capture");

    const { dataUrl, width, height } = await target.capturePng(opts.ssaa ?? 2);
    const shouldDownload = opts.download !== false;
    if (shouldDownload && typeof document !== "undefined") {
      const a = document.createElement("a");
      a.href = dataUrl;
      a.download = `laminate-${target.caseId}.png`;
      a.click();
    }
    return { caseId: target.caseId, width, height, downloaded: shouldDownload };
  }

  async copyText(text: string): Promise<boolean> {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
    return false;
  }
}

let defaultRuntime: SdfRaymarchRuntime | null = null;
export function getDefaultSdfRaymarchRuntime(): SdfRaymarchRuntime {
  return (defaultRuntime ??= new SdfRaymarchRuntime());
}
