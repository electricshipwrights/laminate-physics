import type { MorphApi, SdfHydroCase, UIEvent, UITree } from "@morphable/sdk";
import type { Document as HydroCaseDoc } from "@morphable/kinds/user/laminate/hydro-case";

const CAM_PRESETS: Record<string, { azimuthDeg: number; elevationDeg: number; distanceScale: number }> = {
  camBow: { azimuthDeg: -132, elevationDeg: 24, distanceScale: 1.65 },
  camBeam: { azimuthDeg: -90, elevationDeg: 14, distanceScale: 1.55 },
  camStern: { azimuthDeg: -46, elevationDeg: 20, distanceScale: 1.65 },
  camTop: { azimuthDeg: -90, elevationDeg: 82, distanceScale: 2.05 },
  camKeel: { azimuthDeg: -126, elevationDeg: -16, distanceScale: 1.45 },
};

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

  for (const [key, preset] of Object.entries(CAM_PRESETS)) {
    morph.commands.register(`hydro.viewport.${key}`, async () => {
      await morph.ext.sdfRaymarch.setCameraPreset(preset);
    });
  }

  morph.commands.register("hydro.viewport.camReset", async () => {
    await morph.ext.sdfRaymarch.setCameraPreset({ reset: true });
  });

  morph.commands.register("hydro.viewport.savePng", async () => {
    const res = await morph.ext.sdfRaymarch.capturePng({ viewportId: "primary", ssaa: 2 });
    await morph.ui.toast(`Saved ${res.caseId}.png (${res.width}×${res.height} 2× SSAA)`, "success");
  });

  morph.panels.register("hydro.viewport.main", {
    async render(ctx): Promise<UITree> {
      if (!ctx.documentId) {
        return [{ type: "empty", text: "Select a Hydro Case from the Cases panel." }];
      }
      const doc = await ctx.document<HydroCaseDoc>();
      const c = await getCase(doc.caseId);

      const toolbar: UITree = [
        { type: "button", id: "camBow", label: "Bow", variant: "ghost", tooltip: "Orbit to 3/4 Bow view" },
        { type: "button", id: "camBeam", label: "Beam", variant: "ghost", tooltip: "Orbit to Beam view" },
        { type: "button", id: "camStern", label: "Stern", variant: "ghost", tooltip: "Orbit to 3/4 Stern view" },
        { type: "button", id: "camTop", label: "Top", variant: "ghost", tooltip: "Orbit to Top Plan view" },
        { type: "button", id: "camKeel", label: "Keel", variant: "ghost", tooltip: "Orbit underneath the hull/foils/bulb" },
        { type: "button", id: "camReset", icon: "arrow-path", variant: "ghost", tooltip: "Reset camera to case default" },
        { type: "separator" },
        {
          type: "select",
          id: "modeSelect",
          label: "Shader",
          hideLabel: true,
          bind: "/mode",
          options: [
            { value: "shaded", label: "Shaded" },
            { value: "cutaway", label: "Cutaway SDF" },
            { value: "cutcell", label: "Cut-Cell Voxels" },
            { value: "zebra", label: "Zebra Fairness" },
            { value: "diag", label: "Brick Diag" },
          ],
        },
        { type: "spacer" },
        ...(c?.compareWith
          ? [
              {
                type: "button" as const,
                id: "openSplit",
                label: "A/B Split",
                icon: "view-columns",
                variant: "secondary" as const,
                tooltip: c.compareLabel ?? "Toggle paired A/B case side-by-side",
              },
            ]
          : []),
        {
          type: "button",
          id: "savePng",
          icon: "camera",
          variant: "ghost",
          tooltip: "Save 2× SSAA PNG snapshot",
        },
      ];

      return [
        {
          type: "sdfViewport",
          id: "primary",
          role: "primary",
          caseId: doc.caseId,
          mode: doc.mode,
          quality: doc.quality,
          showWater: doc.showWater,
          showFlowFx: doc.showFlowFx,
          showEnv: doc.showEnv,
          showLines: doc.showLines,
          showFloor: doc.showFloor,
          waveAmpScale: doc.waveAmpScale,
          wakeSpeedMps: doc.wakeSpeedMps,
          helmDeg: doc.helmDeg,
          sliceAxis: doc.sliceAxis,
          sliceFrac: doc.sliceFrac,
          dxCutcell: doc.dxCutcell,
          toolbar,
        },
      ];
    },

    async onEvent(event: UIEvent, ctx): Promise<void> {
      if (event.kind === "click") {
        if (event.id in CAM_PRESETS) {
          await morph.ext.sdfRaymarch.setCameraPreset(CAM_PRESETS[event.id]);
          return;
        }
        if (event.id === "camReset") {
          await morph.ext.sdfRaymarch.setCameraPreset({ reset: true });
          return;
        }
        if (event.id === "savePng") {
          await morph.commands.execute("hydro.viewport.savePng");
          return;
        }
        if (event.id === "openSplit") {
          await morph.commands.execute("hydro.compare.openSplit");
          return;
        }
      }
      if (event.kind === "change" && event.id === "modeSelect" && ctx.documentId) {
        await morph.documents.transact<HydroCaseDoc>(ctx.documentId, "Change shader mode", (d) => {
          d.mode = event.value as HydroCaseDoc["mode"];
        });
      }
    },
  });
}
