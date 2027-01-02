import { useEffect, useRef, useState } from "react";
import { z } from "zod";
import {
  Toolbar,
  UITreeNodes,
  usePreference,
  type ExtensionNodeProps,
  type ExtensionNodeType,
} from "@morphable/core";
import { WebGLSdfRaymarcher } from "@sdf-raymarch/raymarch_gl.js";
import { computeLocalBrickBounds } from "@sdf-raymarch/sdf_brick.js";
import {
  buildFoilRibbonTexData,
  sampleTraceAtTime,
  traceDuration,
} from "@sdf-raymarch/trace_6dof.js";
import {
  fmtBytes,
  fmtSolveTime,
  isSpeedSweepCase,
  type SdfRaymarchRuntime,
} from "./runtime";
import type { CameraState, HydroCase } from "./types";

const finite = z.number().refine(Number.isFinite, { message: "must be a finite number" });

export const sdfViewportNodeSchema = z.strictObject({
  type: z.literal("sdfViewport"),
  id: z.string().min(1),
  caseId: z.string().min(1),
  role: z.enum(["primary", "partner"]).optional(),
  mode: z.enum(["shaded", "cutaway", "cutcell", "zebra", "diag"]).optional(),
  quality: z.enum(["auto", "0.65", "1", "2"]).optional(),
  showWater: z.boolean().optional(),
  showFlowFx: z.boolean().optional(),
  showEnv: z.boolean().optional(),
  showLines: z.boolean().optional(),
  showFloor: z.boolean().optional(),
  waveAmpScale: finite.optional(),
  wakeSpeedMps: finite.optional(),
  helmDeg: finite.optional(),
  sliceAxis: z.enum(["x", "y", "z"]).optional(),
  sliceFrac: finite.min(-1).max(1).optional(),
  dxCutcell: finite.positive().optional(),
  title: z.string().optional(),
  toolbar: z.array(z.unknown()).optional(),
});

export type SdfViewportNodeData = z.infer<typeof sdfViewportNodeSchema>;

function formatRuntimeBadge(c: HydroCase | null): string {
  if (!c) return "";
  if (typeof c.optWallS === "number" && Number.isFinite(c.optWallS) && c.optWallS > 0) {
    return `${fmtSolveTime(c.optWallS)} ${c.optLabel ?? "@grad opt"} · ${fmtSolveTime(c.solveWallS)} ${c.simLabel ?? "sim"}`;
  }
  return fmtSolveTime(c.solveWallS);
}

function formatHudLine(
  runtime: SdfRaymarchRuntime,
  c: HydroCase | null,
  sample: any,
  wakeSpeedMps: number,
  helmDeg: number,
  opts: { width: number; height: number; ssaa: number; mode: string; azimuthDeg: number; elevationDeg: number },
  role: "primary" | "partner",
): string {
  if (!c || !sample) return "Loading…";
  if (isSpeedSweepCase(c)) {
    const pt = runtime.evalSpeedSweepForCase(c, wakeSpeedMps);
    if (pt) {
      return (
        `U ${pt.speedMps.toFixed(1)} m/s (${pt.knots.toFixed(1)} kt · Fn ${pt.fn.toFixed(2)}) · ` +
        `RT ${(pt.rtN / 1000).toFixed(2)} kN (${pt.peKw.toFixed(1)} kW) · ` +
        `Squat ${pt.sinkMm >= 0 ? "+" : ""}${pt.sinkMm.toFixed(1)} mm · Trim ${pt.trimDeg >= 0 ? "+" : ""}${pt.trimDeg.toFixed(2)}°`
      );
    }
  }
  if (c.readoutKind === "prop") {
    const [r] = sample.rpyDeg ?? [0, 0, 0];
    const shaftDeg = ((r % 360) + 360) % 360;
    const rf = runtime.evalRudderPolarForCase(c, helmDeg);
    const rudStr = c.propwash?.rudder
      ? rf
        ? ` · Helm ${helmDeg > 0 ? "+" : ""}${helmDeg.toFixed(0)}° (Fy ${rf.fyN >= 0 ? "+" : ""}${rf.fyN.toFixed(0)} N, Fx ${rf.fxN.toFixed(0)} N)`
        : ` · Helm ${helmDeg > 0 ? "+" : ""}${helmDeg.toFixed(0)}°`
      : "";
    return `Shaft ${shaftDeg.toFixed(0)}° · T ${(sample.fx_n ?? 0).toFixed(1)} N · Q ${(sample.fz_n ?? 0).toFixed(2)} N·m${rudStr}`;
  }
  const [r, p, y] = sample.rpyDeg ?? [0, 0, 0];
  const [cx, cy, cz] = sample.cg ?? [0, 0, 0];
  const [px, py, pz] = sample.pivot ?? [0, 0, 0];
  const dzMm = (cz - pz) * 1000;
  const dxMm = (cx - px) * 1000;
  const dyMm = (cy - py) * 1000;
  const timePart = c.kind === "transient" ? `t ${Number(sample.t_s ?? 0).toFixed(2)} s · ` : "";
  const yawPart = Math.abs(y) > 0.05 ? ` · Yaw ${y >= 0 ? "+" : ""}${y.toFixed(1)}°` : "";
  const horizPart =
    role === "primary" && (Math.abs(dxMm) > 2 || Math.abs(dyMm) > 2)
      ? `Surge ${dxMm >= 0 ? "+" : ""}${dxMm.toFixed(0)} · Sway ${dyMm >= 0 ? "+" : ""}${dyMm.toFixed(0)} · `
      : "";
  const resPart =
    role === "primary"
      ? ` · ${opts.width}×${opts.height}${opts.ssaa >= 2 ? " 2×SSAA" : ""}`
      : "";
  return `${timePart}${horizPart}Heave ${dzMm >= 0 ? "+" : ""}${dzMm.toFixed(1)} mm · Pitch ${p >= 0 ? "+" : ""}${p.toFixed(2)}° · Roll ${r >= 0 ? "+" : ""}${r.toFixed(2)}°${yawPart}${resPart}`;
}

export function createSdfViewportNode(runtime: SdfRaymarchRuntime): ExtensionNodeType {
  function SdfViewportComponent({ node, emit, panel }: ExtensionNodeProps) {
    const spec = node as unknown as SdfViewportNodeData;
    const role = spec.role ?? "primary";
    const ssaaIdlePref = usePreference("sdfRaymarch.ssaaIdle") as boolean | undefined;
    const interactiveScalePref = usePreference("sdfRaymarch.interactiveScale") as number | undefined;

    const stageRef = useRef<HTMLDivElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const hudRef = useRef<HTMLDivElement | null>(null);
    const rmRef = useRef<WebGLSdfRaymarcher | null>(null);

    const [loadingText, setLoadingText] = useState<string | null>("Loading SDF brick & wave field…");
    const [errorText, setErrorText] = useState<string | null>(null);
    const [caseInfo, setCaseInfo] = useState<HydroCase | null>(() => runtime.getCaseSync(spec.caseId));

    // Imperative refs (updated without triggering React re-renders)
    const specRef = useRef(spec);
    specRef.current = spec;
    const prefRef = useRef({ ssaaIdle: ssaaIdlePref ?? true, interactiveScale: interactiveScalePref ?? 0.65 });
    prefRef.current = { ssaaIdle: ssaaIdlePref ?? true, interactiveScale: interactiveScalePref ?? 0.65 };

    const loadedRef = useRef<{ caseObj: HydroCase | null; brick: any; trace: any }>({
      caseObj: null,
      brick: null,
      trace: null,
    });
    const localCamRef = useRef<CameraState>({ ...runtime.camera, panOffset: [...runtime.camera.panOffset] });
    const draggingRef = useRef(false);
    const dragModeRef = useRef<"orbit" | "pan">("orbit");
    const lastPtrRef = useRef<[number, number]>([0, 0]);
    const settledRef = useRef(false);
    const settleTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

    // Sync props into shared runtime when primary viewport updates wakeSpeed / helm / showEnv
    useEffect(() => {
      if (role === "primary") {
        if (spec.wakeSpeedMps !== undefined && Number.isFinite(spec.wakeSpeedMps)) {
          runtime.wakeSpeedMps = spec.wakeSpeedMps;
        }
        if (spec.helmDeg !== undefined && Number.isFinite(spec.helmDeg)) {
          runtime.helmDeg = spec.helmDeg;
        }
        runtime.showEnvAny = spec.showEnv ?? true;
      }
    }, [role, spec.wakeSpeedMps, spec.helmDeg, spec.showEnv]);

    const renderNowRef = useRef<(markSettled?: boolean, override?: Record<string, unknown>) => any>(
      () => null,
    );

    renderNowRef.current = (markSettled = false, override: Record<string, unknown> = {}) => {
      const rm = rmRef.current;
      const stage = stageRef.current;
      const { caseObj, brick, trace } = loadedRef.current;
      if (!rm || !stage || !brick || !caseObj) return null;

      const s = specRef.current;
      const isSweep = isSpeedSweepCase(caseObj);
      const wakeSpeed = s.wakeSpeedMps ?? runtime.wakeSpeedMps ?? caseObj.speedSweep?.defaultSpeedMps ?? 7.0;
      const helmDeg = s.helmDeg ?? runtime.helmDeg ?? caseObj.propwash?.rudder?.helmDeg ?? 18.0;

      // Resolve simulation timestamp for this pane
      let simT = runtime.simTime;
      if (role === "partner" && !isSweep && trace && trace.frames?.length > 1) {
        const durA = Math.max(runtime.duration, 1e-4);
        const t0A = runtime.t0;
        const t0B = trace.frames[0]?.t_s ?? 0;
        const durB = traceDuration(trace);
        simT =
          Math.abs(durA - durB) < 0.25 * Math.max(durA, durB, 0.1)
            ? Math.max(t0B, Math.min(t0B + durB, runtime.simTime))
            : t0B + Math.max(0, Math.min(1, (runtime.simTime - t0A) / durA)) * durB;
      }

      const queryT = isSweep ? wakeSpeed : simT;
      const sample = trace
        ? sampleTraceAtTime(trace, queryT, { interpolate: isSweep ? true : runtime.interpolate })
        : null;

      const showWater = s.showWater ?? caseObj.defaultShowWater ?? true;
      const showFlowFx = s.showFlowFx ?? true;
      const showEnv = s.showEnv ?? true;
      const showLines = s.showLines ?? false;
      const showFloor = s.showFloor ?? false;
      const mode = s.mode ?? "shaded";
      const quality = s.quality ?? "auto";
      const waveAmpScale = s.waveAmpScale ?? caseObj.defaultWaveScale ?? 1.0;

      const sliceAxis = s.sliceAxis ?? "y";
      const sliceNormal =
        sliceAxis === "x" ? [1, 0, 0] : sliceAxis === "z" ? [0, 0, 1] : [0, 1, 0];
      const demihullOffset = trace?.demihullOffset ?? 0.0;
      const { localMin, localMax } = computeLocalBrickBounds(brick.meta, demihullOffset);
      const axIdx = sliceAxis === "x" ? 0 : sliceAxis === "y" ? 1 : 2;
      const sliceFrac = s.sliceFrac ?? 0.0;
      const sliceOffset =
        0.5 * (localMin[axIdx] + localMax[axIdx]) +
        0.5 * sliceFrac * (localMax[axIdx] - localMin[axIdx]);
      const hullScale = Math.max(
        localMax[0] - localMin[0],
        localMax[1] - localMin[1],
        localMax[2] - localMin[2],
        0.5,
      );
      const dxCutcell = s.dxCutcell ?? Math.max(0.018 * hullScale, Math.min(...brick.meta.spacing));

      const rect = stage.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const isTransient = Boolean(trace && trace.frames.length > 1 && !isSweep);
      const isMoving = isSweep ? runtime.steadyMotion && showEnv : runtime.playing && isTransient;
      const multiPane = runtime.listOpenViewports().length > 1;
      const interScale = prefRef.current.interactiveScale;
      let scale = dpr;
      let ssaa = 1;
      if (quality === "0.65") {
        scale = 0.65 * dpr;
      } else if (quality === "1") {
        scale = dpr;
      } else if (quality === "2") {
        scale = dpr;
        ssaa = draggingRef.current ? 1 : 2;
      } else {
        if (draggingRef.current) {
          scale = interScale * dpr;
        } else if (isMoving) {
          scale = Math.min(dpr, multiPane ? 1.0 : 1.25);
        } else if (settledRef.current && prefRef.current.ssaaIdle) {
          scale = dpr;
          ssaa = multiPane ? 1 : 2;
        } else {
          scale = dpr;
        }
      }
      const width = Math.max(160, Math.round(rect.width * scale));
      const height = Math.max(120, Math.round(rect.height * scale));

      const cam = runtime.syncLocked ? runtime.camera : localCamRef.current;

      const basePw = caseObj.propwash ?? null;
      const activePw =
        showFlowFx && basePw
          ? basePw.rudder
            ? { ...basePw, rudder: { ...basePw.rudder, helmDeg } }
            : basePw
          : null;
      const baseWake = caseObj.wakeFx ?? null;
      const activeWake =
        showFlowFx && baseWake
          ? isSweep
            ? { ...baseWake, speedMps: wakeSpeed }
            : baseWake
          : null;
      const envSpeed = isSweep ? wakeSpeed : (baseWake?.speedMps ?? 1.5);

      if (sample && sample.waveA && showWater) {
        rm.setWavePair(sample.waveA, sample.waveB, sample.waveBlend, trace?.globalMaxAbsEta ?? 0);
      } else {
        rm.clearWave();
      }

      if (showFlowFx && sample && sample.volA) {
        rm.setVolumePair(sample.volA, sample.volB, sample.volBlend, caseObj.volParams ?? null);
      } else {
        rm.clearVolume();
      }

      if (showFlowFx && trace && caseObj.vortexRibbons) {
        const ribbonData = buildFoilRibbonTexData(trace, simT, caseObj.vortexRibbons, {
          interpolate: runtime.interpolate,
        });
        rm.setVortexRibbons(ribbonData);
      } else {
        rm.clearVortexRibbons();
      }

      const opts = {
        width,
        height,
        mode,
        azimuthDeg: cam.azimuthDeg,
        elevationDeg: cam.elevationDeg,
        distanceScale: cam.distanceScale,
        panOffset: cam.panOffset,
        cameraMode: cam.cameraMode,
        cameraAnchor: caseObj.cameraAnchor ?? null,
        cg: sample ? sample.cg : [0, 0, 0],
        pivot: sample ? sample.pivot : [0, 0, 0],
        quat: sample ? sample.quat : [1, 0, 0, 0],
        demihullOffset,
        showWater,
        showLines,
        showFloor,
        waveAmpScale,
        sliceNormal,
        sliceOffset,
        dxCutcell,
        ssaa,
        propwash: activePw,
        wakeFx: activeWake,
        courseYawRad: sample?.courseYawRad ?? 0.0,
        envMotion:
          showEnv && baseWake
            ? {
                enabled: true,
                speedMps: envSpeed,
                ...(caseObj.envMotion ?? {}),
                courseYawRad: sample?.courseYawRad ?? 0.0,
                shipXY: sample?.shipXY ?? null,
              }
            : null,
        simTime: isSweep ? runtime.envTravelDist / Math.max(envSpeed, 0.1) : simT,
        ...override,
      };

      const info = rm.render(opts);

      if (hudRef.current) {
        hudRef.current.textContent = formatHudLine(
          runtime,
          caseObj,
          sample,
          wakeSpeed,
          helmDeg,
          {
            width: Number(opts.width),
            height: Number(opts.height),
            ssaa: Number(opts.ssaa),
            mode,
            azimuthDeg: cam.azimuthDeg,
            elevationDeg: cam.elevationDeg,
          },
          role,
        );
      }

      if (!markSettled && !draggingRef.current && !isMoving && quality === "auto") {
        settledRef.current = false;
        if (settleTimerRef.current) clearTimeout(settleTimerRef.current);
        settleTimerRef.current = setTimeout(() => {
          settledRef.current = true;
          renderNowRef.current(true);
        }, 160);
      }

      return info;
    };

    // Initialize WebGL2 renderer & ResizeObserver once per mounted panel instance
    useEffect(() => {
      const canvas = canvasRef.current;
      const stage = stageRef.current;
      if (!canvas || !stage) return;

      let rm: WebGLSdfRaymarcher | null = null;
      try {
        rm = new WebGLSdfRaymarcher(canvas);
        rmRef.current = rm;
        setErrorText(null);
      } catch (err) {
        setErrorText(err instanceof Error ? err.message : String(err));
        return;
      }

      const key = `${panel.instanceId}:${specRef.current.id}`;
      const unregister = runtime.registerViewport(key, {
        viewportId: specRef.current.id,
        role,
        caseId: specRef.current.caseId,
        renderFrame: (markSettled = false) => {
          renderNowRef.current(markSettled);
        },
        capturePng: async (ssaa = 2) => {
          const rect = stage.getBoundingClientRect();
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const w = Math.max(800, Math.round(rect.width * dpr));
          const h = Math.max(500, Math.round(rect.height * dpr));
          renderNowRef.current(true, { width: w, height: h, ssaa });
          const dataUrl = canvas.toDataURL("image/png");
          renderNowRef.current(false);
          return { dataUrl, width: w, height: h };
        },
      });

      const ro = new ResizeObserver(() => {
        settledRef.current = false;
        renderNowRef.current(false);
      });
      ro.observe(stage);

      const unsubCam = runtime.subscribeCamera((cam) => {
        localCamRef.current = { ...cam, panOffset: [...cam.panOffset] };
      });

      return () => {
        if (settleTimerRef.current) clearTimeout(settleTimerRef.current);
        unsubCam();
        ro.disconnect();
        unregister();
        rm?.dispose();
        rmRef.current = null;
      };
    }, [panel.instanceId, role]);

    // Load brick + trace whenever caseId changes
    useEffect(() => {
      let cancelled = false;
      const targetId = spec.caseId;

      (async () => {
        try {
          const c = await runtime.getCase(targetId);
          if (cancelled) return;
          setCaseInfo(c);
          setErrorText(null);
          setLoadingText(
            `Fetching ${c.shortTitle} (${fmtBytes((c.brick?.bytes_gz ?? 0) + c.bytesGz)} gz)…`,
          );

          const [brick, trace] = await Promise.all([
            runtime.loadBrick(c.id),
            runtime.loadTrace(c.id),
          ]);
          if (cancelled) return;

          loadedRef.current = { caseObj: c, brick, trace };
          if (rmRef.current) {
            rmRef.current.setBrick(brick, null);
          }

          if (role === "primary") {
            runtime.syncPrimaryCaseLoaded(c, trace, false);
          }

          // Re-register metadata with latest caseId
          const key = `${panel.instanceId}:${specRef.current.id}`;
          runtime.registerViewport(key, {
            viewportId: specRef.current.id,
            role,
            caseId: c.id,
            renderFrame: (markSettled = false) => {
              renderNowRef.current(markSettled);
            },
            capturePng: async (ssaa = 2) => {
              const canvas = canvasRef.current;
              const stage = stageRef.current;
              if (!canvas || !stage) throw new Error("Canvas not ready");
              const rect = stage.getBoundingClientRect();
              const dpr = Math.min(window.devicePixelRatio || 1, 2);
              const w = Math.max(800, Math.round(rect.width * dpr));
              const h = Math.max(500, Math.round(rect.height * dpr));
              renderNowRef.current(true, { width: w, height: h, ssaa });
              const dataUrl = canvas.toDataURL("image/png");
              renderNowRef.current(false);
              return { dataUrl, width: w, height: h };
            },
          });

          setLoadingText(null);
          settledRef.current = false;
          renderNowRef.current(false);
        } catch (err) {
          if (!cancelled) {
            setLoadingText(null);
            setErrorText(err instanceof Error ? err.message : String(err));
          }
        }
      })();

      return () => {
        cancelled = true;
      };
    }, [spec.caseId, role, panel.instanceId]);

    // Re-render whenever declarative visual props change
    useEffect(() => {
      settledRef.current = false;
      renderNowRef.current(false);
    }, [
      spec.mode,
      spec.quality,
      spec.showWater,
      spec.showFlowFx,
      spec.showEnv,
      spec.showLines,
      spec.showFloor,
      spec.waveAmpScale,
      spec.wakeSpeedMps,
      spec.helmDeg,
      spec.sliceAxis,
      spec.sliceFrac,
      spec.dxCutcell,
    ]);

    // Pointer interaction handlers (imperative, outside React state)
    const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
      if ((e.target as HTMLElement).closest("button, select, input")) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      draggingRef.current = true;
      dragModeRef.current = e.button === 2 || e.shiftKey ? "pan" : "orbit";
      lastPtrRef.current = [e.clientX, e.clientY];
      settledRef.current = false;
      renderNowRef.current(false);
    };

    const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
      if (!draggingRef.current) return;
      const dx = e.clientX - lastPtrRef.current[0];
      const dy = e.clientY - lastPtrRef.current[1];
      lastPtrRef.current = [e.clientX, e.clientY];

      const cam = runtime.syncLocked ? runtime.camera : localCamRef.current;
      let nextAz = cam.azimuthDeg;
      let nextEl = cam.elevationDeg;
      const nextPan: [number, number, number] = [...cam.panOffset];

      if (dragModeRef.current === "orbit") {
        nextAz -= dx * 0.45;
        nextEl = Math.max(-84, Math.min(84, nextEl + dy * 0.35));
      } else {
        const anchorScale = loadedRef.current.caseObj?.cameraAnchor?.scale;
        const m = loadedRef.current.brick?.meta;
        const scale =
          typeof anchorScale === "number" && Number.isFinite(anchorScale) && anchorScale > 0
            ? anchorScale
            : m
              ? Math.max((m.dims[0] - 1) * m.spacing[0], 1.0)
              : 2.0;
        const panRate = 0.002 * scale * cam.distanceScale;
        const az = (nextAz * Math.PI) / 180.0;
        const rx = -Math.sin(az);
        const ry = Math.cos(az);
        nextPan[0] -= dx * panRate * rx;
        nextPan[1] -= dx * panRate * ry;
        nextPan[2] += dy * panRate;
      }

      if (runtime.syncLocked) {
        runtime.setSharedCamera({ azimuthDeg: nextAz, elevationDeg: nextEl, panOffset: nextPan });
      } else {
        localCamRef.current = { ...cam, azimuthDeg: nextAz, elevationDeg: nextEl, panOffset: nextPan };
        renderNowRef.current(false);
      }
    };

    const endDrag = () => {
      if (!draggingRef.current) return;
      draggingRef.current = false;
      renderNowRef.current(false);
    };

    const onWheel = (e: React.WheelEvent<HTMLDivElement>) => {
      e.preventDefault();
      const cam = runtime.syncLocked ? runtime.camera : localCamRef.current;
      const factor = Math.exp(e.deltaY * 0.0012);
      const nextDist = Math.max(0.45, Math.min(6.0, cam.distanceScale * factor));
      if (runtime.syncLocked) {
        runtime.setSharedCamera({ distanceScale: nextDist });
      } else {
        localCamRef.current = { ...cam, distanceScale: nextDist };
        renderNowRef.current(false);
      }
    };

    const onDoubleClick = () => {
      if (runtime.syncLocked) {
        runtime.resetCameraForCase(loadedRef.current.caseObj?.id);
      } else {
        const cam = loadedRef.current.caseObj?.defaultCamera ?? {};
        localCamRef.current = {
          azimuthDeg: cam.azimuthDeg ?? -132,
          elevationDeg: cam.elevationDeg ?? 24,
          distanceScale: cam.distanceScale ?? 1.65,
          panOffset: Array.isArray(cam.panOffset) ? [...cam.panOffset] : [0, 0, 0],
          cameraMode: cam.cameraMode ?? "rest",
        };
        renderNowRef.current(false);
      }
    };

    const toolbarNodes = Array.isArray(spec.toolbar) ? spec.toolbar : [];

    return (
      <div className="flex h-full w-full flex-col overflow-hidden bg-canvas select-none">
        {toolbarNodes.length > 0 && (
          <div className="shrink-0 border-b border-border bg-bg-1 px-1.5 py-0.5">
            <Toolbar>
              <UITreeNodes nodes={toolbarNodes as any} emit={emit} />
            </Toolbar>
          </div>
        )}
        <div
          ref={stageRef}
          className="relative min-h-0 flex-1 overflow-hidden cursor-grab active:cursor-grabbing"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          onContextMenu={(e) => e.preventDefault()}
          onWheel={onWheel}
          onDoubleClick={onDoubleClick}
        >
          <canvas ref={canvasRef} className="block h-full w-full" />

          {/* Top-left case & runtime chip */}
          {caseInfo && (
            <div className="pointer-events-none absolute top-2 left-2 flex flex-wrap items-center gap-1.5">
              <span className="rounded border border-border bg-bg-1/85 px-2 py-0.5 text-xs font-medium text-fg backdrop-blur-xs">
                {spec.title ?? caseInfo.shortTitle}
              </span>
              <span className="rounded border border-border bg-bg-1/85 px-2 py-0.5 font-mono text-[11px] text-fg-secondary backdrop-blur-xs">
                {formatRuntimeBadge(caseInfo)}
              </span>
            </div>
          )}

          {/* Bottom live HUD readout (updated imperatively at 60 fps) */}
          <div
            ref={hudRef}
            className="pointer-events-none absolute right-2 bottom-2 left-2 truncate rounded border border-border bg-bg-1/80 px-2 py-0.5 font-mono text-[11px] text-fg-secondary backdrop-blur-xs"
          >
            Initializing WebGL2…
          </div>

          {loadingText && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-canvas/70 backdrop-blur-[1px]">
              <div className="rounded border border-border bg-bg-1 px-3 py-2 text-xs text-fg shadow-xs">
                {loadingText}
              </div>
            </div>
          )}

          {errorText && (
            <div className="absolute inset-4 flex items-center justify-center">
              <div className="max-w-md rounded border border-danger bg-bg-1 p-3 text-xs text-danger">
                {errorText}
              </div>
            </div>
          )}
        </div>
      </div>
    );
  }

  return {
    type: "sdfViewport",
    schema: sdfViewportNodeSchema,
    component: SdfViewportComponent,
  };
}
