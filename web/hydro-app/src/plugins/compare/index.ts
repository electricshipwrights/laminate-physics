import type { MorphApi, UIEvent, UITree } from "@morphable/sdk";
import type { Document as HydroCaseDoc } from "@morphable/kinds/user/laminate/hydro-case";

function splitViewportLeafInPlace(layout: any): any | null {
  const clone = JSON.parse(JSON.stringify(layout));
  const panels = clone?.panels;
  const root = clone?.grid?.root;
  if (!panels || !root) return null;

  // Find the leaf containing hydro.viewport.main and split it 50/50 horizontally with hydro.compare.partner
  let splitDone = false;
  let maxGroupId = 0;
  const scanIds = (node: any) => {
    if (!node) return;
    if (node.type === "leaf" && node.data?.id) {
      const n = Number(node.data.id);
      if (Number.isFinite(n) && n > maxGroupId) maxGroupId = n;
    } else if (node.type === "branch" && Array.isArray(node.data)) {
      node.data.forEach(scanIds);
    }
  };
  scanIds(root);

  const transform = (node: any): any => {
    if (!node) return node;
    if (node.type === "leaf" && Array.isArray(node.data?.views)) {
      if (node.data.views.includes("hydro.viewport.main")) {
        splitDone = true;
        const size = node.size ?? 500;
        const partnerGroup = {
          type: "leaf",
          size: Math.round(size / 2),
          data: {
            views: ["hydro.compare.partner"],
            activeView: "hydro.compare.partner",
            id: String(maxGroupId + 1),
          },
        };
        const mainGroup = {
          ...node,
          size: Math.round(size / 2),
        };
        return {
          type: "branch",
          size,
          data: [mainGroup, partnerGroup],
        };
      }
      return node;
    }
    if (node.type === "branch" && Array.isArray(node.data)) {
      return { ...node, data: node.data.map(transform) };
    }
    return node;
  };

  clone.grid.root = transform(root);
  if (!splitDone) return null;
  panels["hydro.compare.partner"] = {
    id: "hydro.compare.partner",
    contentComponent: "morphable-panel",
    title: "A/B Partner 3D",
    params: {},
  };
  return clone;
}

export function activate(morph: MorphApi): void {
  morph.commands.register("hydro.compare.openSplit", async () => {
    const panels = await morph.layout.listPanels();
    const isAlreadyOpen = panels.some((p) => p.id === "hydro.compare.partner" && p.visible);
    if (isAlreadyOpen) {
      await morph.panels.close("hydro.compare.partner");
      await morph.ext.sdfRaymarch.setUrlState({ split: false });
      return;
    }
    await morph.ext.sdfRaymarch.setTransport({ syncLocked: true });
    try {
      const cur = await morph.layout.get();
      const next = splitViewportLeafInPlace(cur);
      if (next) {
        await morph.layout.set(next);
      } else {
        await morph.panels.open("hydro.compare.partner");
      }
    } catch {
      await morph.panels.open("hydro.compare.partner");
    }
    await morph.ext.sdfRaymarch.setUrlState({ split: true });
  });

  morph.commands.register("hydro.compare.swapPartner", async () => {
    const activeId = await morph.documents.active();
    if (!activeId) return;
    const doc = await morph.documents.get<HydroCaseDoc>(activeId);
    const c = await morph.ext.sdfRaymarch.caseInfo(doc.caseId);
    const partnerId = doc.compareOverrideId || c.compareWith;
    if (!partnerId) {
      await morph.ui.toast("This case has no paired A/B partner — pick one in A/B Partner 3D.", "info");
      return;
    }
    await morph.commands.execute("hydro.case-catalog.selectCase", {
      caseId: partnerId,
      preservePairParams: true,
    });
  });

  morph.commands.register("hydro.compare.toggleSync", async () => {
    const t = await morph.ext.sdfRaymarch.getTransport();
    const next = await morph.ext.sdfRaymarch.setTransport({ syncLocked: !t.syncLocked });
    await morph.ui.toast(
      next.syncLocked ? "Camera & time sync locked across A/B viewports" : "Viewports unlocked (independent orbit)",
      "info",
    );
    await morph.panels.update("hydro.compare.partner");
  });

  morph.panels.register("hydro.compare.partner", {
    async render(ctx): Promise<UITree> {
      if (!ctx.documentId) {
        return [{ type: "empty", text: "Open a Hydro Case to compare side-by-side." }];
      }
      const doc = await ctx.document<HydroCaseDoc>();
      const [m, c, t] = await Promise.all([
        morph.ext.sdfRaymarch.manifest(),
        morph.ext.sdfRaymarch.caseInfo(doc.caseId),
        morph.ext.sdfRaymarch.getTransport(),
      ]);

      const partnerId =
        doc.compareOverrideId ||
        c.compareWith ||
        m.cases.find((x) => x.id !== c.id)?.id ||
        c.id;

      const partnerOptions = m.cases.map((x) => ({
        value: x.id,
        label: x.shortTitle,
        detail: x.id === c.compareWith ? "Paired" : undefined,
      }));

      return [
        {
          type: "sdfViewport",
          id: "partner",
          role: "partner",
          caseId: partnerId,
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
          toolbar: [
            {
              type: "select",
              id: "partnerSelect",
              label: "Partner",
              hideLabel: true,
              value: partnerId,
              options: partnerOptions,
            },
            {
              type: "toggle",
              id: "syncLock",
              value: t.syncLocked,
              icon: t.syncLocked ? "lock-closed" : "lock-open",
              label: t.syncLocked ? "Synced" : "Free",
              tooltip: "Lock camera orbit, playback time, and wake speed between A and B",
            },
            {
              type: "button",
              id: "swapAB",
              icon: "arrows-right-left",
              label: "Swap",
              variant: "ghost",
              tooltip: "Swap primary case with partner",
            },
            { type: "spacer" },
            {
              type: "button",
              id: "savePartnerPng",
              icon: "camera",
              label: "PNG",
              variant: "ghost",
              tooltip: "Save 2× SSAA PNG of Partner viewport",
            },
          ],
        },
      ];
    },

    async onEvent(event: UIEvent, ctx): Promise<void> {
      if (event.kind === "change" && event.id === "partnerSelect" && ctx.documentId) {
        await morph.documents.transact<HydroCaseDoc>(ctx.documentId, "Choose A/B partner", (d) => {
          d.compareOverrideId = String(event.value);
        });
        return;
      }
      if (event.kind === "change" && event.id === "syncLock") {
        await morph.ext.sdfRaymarch.setTransport({ syncLocked: Boolean(event.value) });
        await morph.panels.update("hydro.compare.partner");
        return;
      }
      if (event.kind === "click" && event.id === "swapAB") {
        await morph.commands.execute("hydro.compare.swapPartner");
        return;
      }
      if (event.kind === "click" && event.id === "savePartnerPng") {
        const res = await morph.ext.sdfRaymarch.capturePng({ viewportId: "partner", ssaa: 2 });
        await morph.ui.toast(`Saved ${res.caseId}.png (${res.width}×${res.height})`, "success");
      }
    },
  });
}
