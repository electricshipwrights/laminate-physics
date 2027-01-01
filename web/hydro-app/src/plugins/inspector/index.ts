import type { MorphApi, SdfHydroCase, UIEvent, UITree } from "@morphable/sdk";
import type { Document as HydroCaseDoc } from "@morphable/kinds/user/laminate/hydro-case";

export function activate(morph: MorphApi): void {
  const caseCache = new Map<string, SdfHydroCase>();

  async function getCase(caseId: string): Promise<SdfHydroCase | null> {
    if (caseCache.has(caseId)) return caseCache.get(caseId)!;
    try {
      const c = await morph.ext.sdfRaymarch.caseInfo(caseId);
      caseCache.set(caseId, c);
      return c;
    } catch {
      return null;
    }
  }

  // 1. Contextual Case Controls (Wake Speed Sweep, 3D CFD Rudder Helm, or Key Run Summary + Slice Plane)
  morph.properties.register("hydro.inspector.controls", {
    async render(ctx): Promise<UITree> {
      const doc = await ctx.document<HydroCaseDoc>();
      const c = await getCase(doc.caseId);
      if (!c) return [];

      const nodes: UITree = [];

      // Wake Speed Sweep controls
      if (c.speedSweep && c.speedSweep.points.length >= 2) {
        const pts = c.speedSweep.points;
        const uMin = pts[0].speedMps;
        const uMax = pts[pts.length - 1].speedMps;
        const [ev, transport] = await Promise.all([
          morph.ext.sdfRaymarch.evalSpeedSweep(c.id, doc.wakeSpeedMps),
          morph.ext.sdfRaymarch.getTransport(),
        ]);

        const presets = pts
          .filter((p) => [3, 5, 7, 8].includes(Math.round(p.speedMps)))
          .map((p) => ({
            type: "button" as const,
            id: `speed:${p.speedMps}`,
            label: `${p.speedMps} m/s`,
            variant:
              Math.abs(doc.wakeSpeedMps - p.speedMps) < 0.08
                ? ("primary" as const)
                : ("secondary" as const),
          }));

        nodes.push(
          {
            type: "slider",
            id: "wakeSpeedMps",
            label: `Wake Speed (${doc.wakeSpeedMps.toFixed(1)} m/s)`,
            min: uMin,
            max: uMax,
            step: 0.1,
            bind: "/wakeSpeedMps",
          },
          {
            type: "row",
            gap: "small",
            wrap: true,
            children: [
              ...presets,
              {
                type: "button",
                id: "toggleSteadyMotion",
                label: transport.steadyMotion ? "Pause buoys" : "Move buoys",
                icon: transport.steadyMotion ? "pause" : "play",
                variant: "ghost",
              },
            ],
          },
        );
        if (ev) {
          nodes.push({
            type: "details",
            items: [
              {
                label: "Speed / Froude",
                value: `${ev.speedMps.toFixed(1)} m/s (${ev.knots.toFixed(1)} kt · Fn ${ev.fn.toFixed(2)})`,
              },
              {
                label: "Total Drag / Power",
                value: `${(ev.rtN / 1000).toFixed(2)} kN · ${ev.peKw.toFixed(1)} kW`,
              },
              {
                label: "Wave / Friction",
                value: `Rw ${(ev.rwN / 1000).toFixed(2)} kN · Rf ${(ev.rfN / 1000).toFixed(2)} kN`,
              },
              {
                label: "2-DOF Squat / Trim",
                value: `${ev.sinkMm >= 0 ? "+" : ""}${ev.sinkMm.toFixed(1)} mm · ${ev.trimDeg >= 0 ? "+" : ""}${ev.trimDeg.toFixed(2)}°`,
              },
              {
                label: "Dry Transom",
                value: `${ev.dryPct.toFixed(0)}%`,
              },
            ],
          });
        }
      }

      if (c.propwash?.rudder) {
        if (nodes.length > 0) nodes.push({ type: "separator" });
        // 3D k-omega SST Rudder Helm controls
        const rf = await morph.ext.sdfRaymarch.evalRudderPolar(c.id, doc.helmDeg);
        nodes.push(
          {
            type: "slider",
            id: "helmDeg",
            label: `Rudder Helm (${doc.helmDeg > 0 ? "+" : ""}${doc.helmDeg.toFixed(0)}°)`,
            min: -30,
            max: 30,
            step: 1,
            bind: "/helmDeg",
          },
          {
            type: "row",
            gap: "small",
            children: [
              { type: "button", id: "helm:-18", label: "Port -18°", variant: "secondary" },
              { type: "button", id: "helm:0", label: "0°", variant: "secondary" },
              { type: "button", id: "helm:18", label: "Stbd +18°", variant: "secondary" },
            ],
          },
        );
        if (rf) {
          nodes.push({
            type: "details",
            items: [
              {
                label: "Side Force Fy / CL",
                value: `${rf.fyN >= 0 ? "+" : ""}${rf.fyN.toFixed(0)} N (CL ${rf.cl >= 0 ? "+" : ""}${rf.cl.toFixed(2)})`,
              },
              {
                label: "Drag Fx / CD",
                value: `${rf.fxN.toFixed(0)} N (CD ${rf.cd.toFixed(2)})`,
              },
              {
                label: "Stock Moment Mz",
                value: `${rf.mzNm >= 0 ? "+" : ""}${rf.mzNm.toFixed(2)} N·m`,
              },
            ],
          });
        }
      }

      if (nodes.length === 0) {
        // Transient / non-sweep case quick summary
        nodes.push({
          type: "details",
          items: [
            { label: "Solver", value: c.solver },
            { label: "Regime", value: c.tableRow.regime },
            { label: "Key Result", value: c.tableRow.keyResult },
            { label: "Grid / Tank", value: c.tableRow.grid },
          ],
        });
      }

      // Slice / Cut-Cell plane controls when active
      if (doc.mode === "cutaway" || doc.mode === "cutcell") {
        nodes.push(
          { type: "separator" },
          {
            type: "segmented",
            id: "sliceAxis",
            label: "Slice Axis",
            bind: "/sliceAxis",
            options: [
              { value: "x", label: "X Station" },
              { value: "y", label: "Y Center" },
              { value: "z", label: "Z Water" },
            ],
          },
          {
            type: "slider",
            id: "sliceFrac",
            label: `Slice Offset (${Math.round(doc.sliceFrac * 100)}%)`,
            min: -1,
            max: 1,
            step: 0.01,
            bind: "/sliceFrac",
          },
        );
        if (doc.mode === "cutcell") {
          nodes.push({
            type: "slider",
            id: "dxCutcell",
            label: `Voxel dx (${Math.round(doc.dxCutcell * 1000)} mm)`,
            min: 0.01,
            max: 0.25,
            step: 0.005,
            bind: "/dxCutcell",
          });
        }
      }

      return nodes;
    },

    async onEvent(event: UIEvent, ctx): Promise<void> {
      if (event.kind === "change" && event.id === "wakeSpeedMps") {
        const u = Number(event.value);
        await morph.ext.sdfRaymarch.setTransport({ wakeSpeedMps: u });
        await morph.documents.transact<HydroCaseDoc>(
          ctx.documentId,
          "Adjust wake speed",
          (d) => {
            d.wakeSpeedMps = u;
          },
          { phase: event.phase },
        );
        return;
      }
      if (event.kind === "click" && event.id.startsWith("speed:")) {
        const u = Number(event.id.slice("speed:".length));
        await morph.ext.sdfRaymarch.setTransport({ wakeSpeedMps: u });
        await morph.documents.transact<HydroCaseDoc>(ctx.documentId, `Set speed ${u} m/s`, (d) => {
          d.wakeSpeedMps = u;
        });
        return;
      }
      if (event.kind === "click" && event.id === "toggleSteadyMotion") {
        const t = await morph.ext.sdfRaymarch.getTransport();
        await morph.ext.sdfRaymarch.setTransport({ steadyMotion: !t.steadyMotion });
        return;
      }
      if (event.kind === "change" && event.id === "helmDeg") {
        const deg = Number(event.value);
        await morph.ext.sdfRaymarch.setTransport({ helmDeg: deg });
        await morph.documents.transact<HydroCaseDoc>(
          ctx.documentId,
          "Steer rudder helm",
          (d) => {
            d.helmDeg = deg;
          },
          { phase: event.phase },
        );
        return;
      }
      if (event.kind === "click" && event.id.startsWith("helm:")) {
        const deg = Number(event.id.slice("helm:".length));
        await morph.ext.sdfRaymarch.setTransport({ helmDeg: deg });
        await morph.documents.transact<HydroCaseDoc>(ctx.documentId, `Set helm ${deg}°`, (d) => {
          d.helmDeg = deg;
        });
        return;
      }
      if (event.kind === "change") {
        await morph.documents.transact<HydroCaseDoc>(
          ctx.documentId,
          `Adjust ${event.id}`,
          (d) => {
            if (event.id === "sliceAxis") d.sliceAxis = event.value as HydroCaseDoc["sliceAxis"];
            else if (event.id === "sliceFrac") d.sliceFrac = Number(event.value);
            else if (event.id === "dxCutcell") d.dxCutcell = Number(event.value);
          },
          { phase: event.phase },
        );
      }
    },
  });

  // 2. Display & Environment section
  morph.properties.register("hydro.inspector.display", {
    async render(ctx): Promise<UITree> {
      const doc = await ctx.document<HydroCaseDoc>();
      return [
        {
          type: "select",
          id: "mode",
          label: "Shader Mode",
          bind: "/mode",
          options: [
            { value: "shaded", label: "Shaded (Hull + Ocean)" },
            { value: "cutaway", label: "Cutaway SDF Contours" },
            { value: "cutcell", label: "Cut-Cell 3D DDA Voxels" },
            { value: "zebra", label: "Zebra Fairness" },
            { value: "diag", label: "Two-Level Brick Diag" },
          ],
        },
        {
          type: "select",
          id: "quality",
          label: "Render Quality",
          bind: "/quality",
          options: [
            { value: "auto", label: "Auto (2× SSAA idle)" },
            { value: "0.65", label: "Fast (0.65×)" },
            { value: "1", label: "Native (1×)" },
            { value: "2", label: "2×2 SSAA" },
          ],
        },
        {
          type: "grid",
          columns: 2,
          gap: "small",
          children: [
            { type: "checkbox", id: "showWater", label: "Free Surface", bind: "/showWater" },
            { type: "checkbox", id: "showFlowFx", label: "Wake / Flow FX", bind: "/showFlowFx" },
            { type: "checkbox", id: "showEnv", label: "Shore & Buoys", bind: "/showEnv" },
            { type: "checkbox", id: "showLines", label: "Hull Lines", bind: "/showLines" },
            { type: "checkbox", id: "showFloor", label: "Tank Floor", bind: "/showFloor" },
          ],
        },
        {
          type: "slider",
          id: "waveAmpScale",
          label: `Wave Scale (${doc.waveAmpScale.toFixed(2)}×)`,
          min: 0,
          max: 3.5,
          step: 0.05,
          bind: "/waveAmpScale",
        },
      ];
    },

    async onEvent(event: UIEvent, ctx): Promise<void> {
      if (event.kind !== "change") return;
      const field = event.id;
      await morph.documents.transact<HydroCaseDoc>(
        ctx.documentId,
        `Update ${field}`,
        (d) => {
          if (field === "mode") d.mode = event.value as HydroCaseDoc["mode"];
          else if (field === "quality") d.quality = event.value as HydroCaseDoc["quality"];
          else if (field === "showWater") d.showWater = Boolean(event.value);
          else if (field === "showFlowFx") d.showFlowFx = Boolean(event.value);
          else if (field === "showEnv") d.showEnv = Boolean(event.value);
          else if (field === "showLines") d.showLines = Boolean(event.value);
          else if (field === "showFloor") d.showFloor = Boolean(event.value);
          else if (field === "waveAmpScale") d.waveAmpScale = Number(event.value);
        },
        { phase: event.phase },
      );
    },
  });
}
