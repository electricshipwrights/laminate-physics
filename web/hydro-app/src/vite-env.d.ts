/// <reference types="vite/client" />

declare module "@sdf-raymarch/raymarch_gl.js" {
  export const RENDER_MODES: Record<string, number>;
  export class WebGLSdfRaymarcher {
    canvas: HTMLCanvasElement;
    gl: WebGL2RenderingContext;
    rendererInfo: string;
    contextLost: boolean;
    constructor(canvas: HTMLCanvasElement);
    setBrick(brick: unknown, adj: unknown): void;
    setWavePair(waveA: unknown, waveB: unknown, blend: number, globalMaxAbsEta: number): void;
    clearWave(): void;
    setVolumePair(volA: unknown, volB: unknown, blend: number, params: unknown): void;
    clearVolume(): void;
    setVortexRibbons(ribbonData: unknown): void;
    clearVortexRibbons(): void;
    render(opts: Record<string, unknown>): Record<string, unknown>;
    dispose(): void;
  }
}

declare module "@sdf-raymarch/sdf_brick.js" {
  export function loadBrickFromUrl(url: string, name?: string): Promise<any>;
  export function computeLocalBrickBounds(
    meta: any,
    demihullOffset?: number,
  ): { localMin: [number, number, number]; localMax: [number, number, number] };
}

declare module "@sdf-raymarch/trace_6dof.js" {
  export function loadTraceFromUrl(url: string): Promise<any>;
  export function sampleTraceAtTime(
    trace: any,
    t: number,
    opts?: { interpolate?: boolean },
  ): any;
  export function traceDuration(trace: any): number;
  export function buildFoilRibbonTexData(
    trace: any,
    t: number,
    cfg: any,
    opts?: { interpolate?: boolean },
  ): any;
}
