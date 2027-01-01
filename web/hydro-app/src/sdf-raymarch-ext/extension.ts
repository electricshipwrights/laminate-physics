import { z } from "zod";
import type { ApiExtension } from "@morphable/core";
import type { PreferenceSpec } from "@morphable/sdk";
import {
  getDefaultSdfRaymarchRuntime,
  type SdfRaymarchRuntime,
} from "./runtime";
import { createSdfViewportNode } from "./SdfViewport";
import { SDF_RAYMARCH_TYPINGS } from "./typings";
import { SDF_RAYMARCH_LLM_NOTES } from "./llm-notes";

export const SDF_RAYMARCH_EXTENSION_ID = "sdfRaymarch";

const finite = z.number().refine(Number.isFinite, { message: "must be a finite number" });
const vec3 = z.tuple([finite, finite, finite]);

export const SDF_RAYMARCH_PREFERENCES: PreferenceSpec[] = [
  {
    id: "ssaaIdle",
    title: "2× SSAA when idle",
    description: "Supersample the WebGL2 SDF raymarcher at 2×2 when playback and orbiting pause.",
    type: "boolean",
    default: true,
  },
  {
    id: "interactiveScale",
    title: "Interactive orbit scale",
    description: "Resolution multiplier while dragging the camera.",
    type: "number",
    default: 0.65,
    min: 0.35,
    max: 1.0,
    step: 0.05,
  },
  {
    id: "syncByDefault",
    title: "Sync A/B viewports by default",
    description: "Lock camera orbit, playback time, and wake speed across open viewports.",
    type: "boolean",
    default: true,
  },
];

export type SdfRaymarchExtension = ApiExtension & { runtime: SdfRaymarchRuntime };

export function sdfRaymarchExtension(
  runtime: SdfRaymarchRuntime = getDefaultSdfRaymarchRuntime(),
): SdfRaymarchExtension {
  const viewportNode = createSdfViewportNode(runtime);

  return {
    id: SDF_RAYMARCH_EXTENSION_ID,
    title: "WebGL2 SDF Raymarcher",
    typesSource: SDF_RAYMARCH_TYPINGS,
    llmNotes: SDF_RAYMARCH_LLM_NOTES,
    preferences: SDF_RAYMARCH_PREFERENCES,
    nodes: [viewportNode],
    runtime,

    argsSchema: {
      manifest: z.tuple([]),
      caseInfo: z.tuple([z.string().min(1)]),
      traceSeries: z.tuple([z.string().min(1)]),
      evalSpeedSweep: z.tuple([z.string().min(1), finite]),
      evalRudderPolar: z.tuple([z.string().min(1), finite]),
      getTransport: z.tuple([]),
      setTransport: z.tuple([
        z.strictObject({
          playing: z.boolean().optional(),
          steadyMotion: z.boolean().optional(),
          simTime: finite.optional(),
          playbackSpeed: finite.positive().optional(),
          interpolate: z.boolean().optional(),
          syncLocked: z.boolean().optional(),
          wakeSpeedMps: finite.optional(),
          helmDeg: finite.optional(),
        }),
      ]),
      stepFrame: z.tuple([finite.int()]),
      setCameraPreset: z.tuple([
        z.strictObject({
          reset: z.boolean().optional(),
          caseId: z.string().min(1).optional(),
          azimuthDeg: finite.optional(),
          elevationDeg: finite.optional(),
          distanceScale: finite.positive().optional(),
          panOffset: vec3.optional(),
        }),
      ]),
      onTransportChange: z.tuple([z.any()]),
      capturePng: z.union([
        z.tuple([]),
        z.tuple([
          z.strictObject({
            viewportId: z.string().min(1).optional(),
            ssaa: finite.int().min(1).max(2).optional(),
            download: z.boolean().optional(),
          }),
        ]),
      ]),
      copyText: z.tuple([z.string()]),
      initialUrlParams: z.tuple([]),
      setUrlState: z.tuple([
        z.strictObject({
          caseId: z.string().min(1).optional(),
          split: z.boolean().optional(),
        }),
      ]),
    },

    host(ctx) {
      return {
        manifest: () => runtime.loadManifest(),
        caseInfo: (caseId: string) => runtime.getCase(caseId),
        traceSeries: (caseId: string) => runtime.getTraceSeries(caseId),
        evalSpeedSweep: async (caseId: string, speedMps: number) => {
          const c = await runtime.getCase(caseId);
          return runtime.evalSpeedSweepForCase(c, speedMps);
        },
        evalRudderPolar: async (caseId: string, helmDeg: number) => {
          const c = await runtime.getCase(caseId);
          return runtime.evalRudderPolarForCase(c, helmDeg);
        },
        getTransport: () => runtime.getTransportSnapshot(),
        setTransport: (patch: Parameters<SdfRaymarchRuntime["setTransport"]>[0]) =>
          runtime.setTransport(patch),
        stepFrame: (delta: number) => runtime.stepFrame(delta),
        setCameraPreset: (preset: {
          reset?: boolean;
          caseId?: string;
          azimuthDeg?: number;
          elevationDeg?: number;
          distanceScale?: number;
          panOffset?: [number, number, number];
        }) => {
          if (preset.reset) {
            runtime.resetCameraForCase(preset.caseId);
            return;
          }
          runtime.setSharedCamera({
            ...(preset.azimuthDeg !== undefined ? { azimuthDeg: preset.azimuthDeg } : {}),
            ...(preset.elevationDeg !== undefined ? { elevationDeg: preset.elevationDeg } : {}),
            ...(preset.distanceScale !== undefined ? { distanceScale: preset.distanceScale } : {}),
            panOffset: preset.panOffset ?? [0, 0, 0],
          });
        },
        onTransportChange: (rawCb: unknown) => {
          const cb = ctx.callback(rawCb as (snap: unknown) => void);
          const unsub = runtime.subscribeTransport((snap) => {
            void cb(snap).catch(() => {});
          });
          const disp = { dispose: unsub };
          ctx.track(disp);
          return disp;
        },
        capturePng: (opts?: { viewportId?: string; ssaa?: number; download?: boolean }) =>
          runtime.capturePng(opts ?? {}),
        copyText: (text: string) => runtime.copyText(text),
        initialUrlParams: () => runtime.getInitialUrlParams(),
        setUrlState: (opts: { caseId?: string; split?: boolean }) => runtime.setUrlState(opts),
      };
    },

    workspacePrompt() {
      const m = runtime.getManifestSync();
      const open = runtime.listOpenViewports();
      const snap = runtime.getTransportSnapshot();
      const lines = [
        `Active hydro case: ${snap.activeCaseId} (${snap.kind}, syncLocked=${snap.syncLocked})`,
      ];
      if (snap.isSpeedSweep) {
        lines.push(`Wake speed sweep: ${snap.wakeSpeedMps.toFixed(1)} m/s`);
      } else if (snap.frameCount > 1) {
        lines.push(
          `Playback: ${snap.playing ? "playing" : "paused"} at t=${snap.simTime.toFixed(2)}s / ${(snap.t0 + snap.duration).toFixed(2)}s`,
        );
      }
      if (open.length) {
        lines.push(
          `Open sdfViewports: ${open.map((v) => `${v.viewportId}(${v.role}:${v.caseId})`).join(", ")}`,
        );
      }
      if (m) {
        lines.push(`Available precomputed cases (${m.cases.length}): ${m.cases.map((c) => c.id).join(", ")}`);
      }
      return lines.join("\n");
    },
  };
}
