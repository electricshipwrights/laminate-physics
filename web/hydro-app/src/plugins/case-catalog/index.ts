import type {
  Badge,
  ListItem,
  MorphApi,
  SdfHydroCase,
  SdfResultsManifest,
  UIEvent,
  UITree,
  ValidationIssue,
} from "@morphable/sdk";
import type { Document as HydroCaseDoc } from "@morphable/kinds/user/laminate/hydro-case";

const KIND_ID = "user/laminate/hydro-case";

function fmtTime(sec: number | undefined): string {
  if (typeof sec !== "number" || !Number.isFinite(sec) || sec <= 0) return "—";
  if (sec < 1.0) return `${Math.round(sec * 1000)} ms`;
  if (sec < 10.0) return `${sec.toFixed(2)} s`;
  return `${sec.toFixed(1)} s`;
}

function normalizePlotSeries(raw: string | undefined): HydroCaseDoc["plotSeries"] {
  if (raw === "forces") return "forces";
  if (raw === "translation") return "translation";
  return "angles";
}

function defaultsForCase(c: SdfHydroCase | undefined): HydroCaseDoc {
  return {
    caseId: c?.id ?? "nootka-hullwave",
    mode: "shaded",
    quality: "auto",
    showWater: c?.defaultShowWater !== false,
    showFlowFx: true,
    showEnv: true,
    showLines: false,
    showFloor: false,
    waveAmpScale: c?.defaultWaveScale ?? 1.0,
    wakeSpeedMps: c?.speedSweep?.defaultSpeedMps ?? 7.0,
    helmDeg: c?.propwash?.rudder?.helmDeg ?? 18.0,
    sliceAxis: "y",
    sliceFrac: 0.0,
    dxCutcell: 0.04,
    plotSeries: normalizePlotSeries(c?.defaultPlotSeries),
    compareOverrideId: "",
  };
}

export async function activate(morph: MorphApi): Promise<void> {
  const filterState = morph.state.perPanel(() => ({ category: "all" }));
  let manifestCache: SdfResultsManifest | null = null;

  async function getManifest(): Promise<SdfResultsManifest> {
    if (!manifestCache) {
      manifestCache = await morph.ext.sdfRaymarch.manifest();
    }
    return manifestCache;
  }

  morph.documents.provideKind<HydroCaseDoc>(KIND_ID, {
    async seed() {
      const [m, urlParams] = await Promise.all([
        getManifest(),
        morph.ext.sdfRaymarch.initialUrlParams(),
      ]);
      const chosen =
        (urlParams.caseId ? m.cases.find((c) => c.id === urlParams.caseId) : undefined) ??
        m.cases[0];
      const doc = defaultsForCase(chosen);
      if (urlParams.mode) doc.mode = urlParams.mode;
      if (urlParams.quality) doc.quality = urlParams.quality;
      return doc;
    },
    validate(doc): ValidationIssue[] {
      const issues: ValidationIssue[] = [];
      if (!doc.caseId) {
        issues.push({ path: "/caseId", message: "Case ID must be non-empty" });
      }
      if (doc.waveAmpScale < 0 || doc.waveAmpScale > 5) {
        issues.push({ path: "/waveAmpScale", message: "Wave amplitude scale must be in [0, 5]" });
      }
      if (doc.helmDeg < -45 || doc.helmDeg > 45) {
        issues.push({ path: "/helmDeg", message: "Helm angle must be in [-45, 45] deg" });
      }
      return issues;
    },
    summarize(doc) {
      const c = manifestCache?.cases.find((x) => x.id === doc.caseId);
      const label = c ? `${c.shortTitle} (${c.solver})` : doc.caseId;
      return `Hydro Case: ${label}, mode=${doc.mode}, U=${doc.wakeSpeedMps.toFixed(1)} m/s, helm=${doc.helmDeg.toFixed(0)} deg`;
    },
  });

  async function applyCaseToDoc(
    docId: string,
    caseId: string,
    preservePairParams = false,
  ): Promise<void> {
    const m = await getManifest();
    const target = m.cases.find((c) => c.id === caseId);
    if (!target) return;

    const prev = await morph.documents.get<HydroCaseDoc>(docId);
    const prevCase = m.cases.find((c) => c.id === prev.caseId);
    const isPairedFlip =
      preservePairParams ||
      Boolean(
        prevCase &&
          prevCase.id !== target.id &&
          (prevCase.compareWith === target.id || target.compareWith === prevCase.id),
      );

    await morph.documents.transact<HydroCaseDoc>(docId, `Switch to ${target.shortTitle}`, (d) => {
      d.caseId = target.id;
      d.compareOverrideId = "";
      d.plotSeries = normalizePlotSeries(target.defaultPlotSeries);
      if (!isPairedFlip) {
        d.showWater = target.defaultShowWater !== false;
        d.waveAmpScale = target.defaultWaveScale ?? 1.0;
        d.wakeSpeedMps = target.speedSweep?.defaultSpeedMps ?? 7.0;
        d.helmDeg = target.propwash?.rudder?.helmDeg ?? 18.0;
      } else {
        if (target.speedSweep) {
          const pts = target.speedSweep.points;
          const uMin = pts[0].speedMps;
          const uMax = pts[pts.length - 1].speedMps;
          d.wakeSpeedMps = Math.max(uMin, Math.min(uMax, d.wakeSpeedMps));
        }
      }
    });
    await morph.documents.rename(docId, target.shortTitle);
    await morph.ext.sdfRaymarch.setUrlState({ caseId: target.id });
    await morph.panels.update("hydro.case-catalog.gallery");
  }

  async function ensureActiveHydroDoc(): Promise<string> {
    const active = await morph.documents.active();
    if (active) {
      const info = await morph.documents.info(active);
      if (info.kind === KIND_ID) return active;
    }
    const open = await morph.documents.list();
    const existing = open.find((d) => d.kind === KIND_ID);
    if (existing) {
      await morph.documents.activate(existing.id);
      return existing.id;
    }
    return morph.documents.create(KIND_ID, "Nootka Kelvin Wake");
  }

  morph.commands.register("hydro.case-catalog.selectCase", async (args) => {
    const payload =
      typeof args === "string"
        ? { caseId: args, preservePairParams: false }
        : ((args as { caseId?: string; preservePairParams?: boolean } | undefined) ?? {});
    if (!payload.caseId) return;
    const docId = await ensureActiveHydroDoc();
    await applyCaseToDoc(docId, payload.caseId, Boolean(payload.preservePairParams));
  });

  morph.commands.register("hydro.case-catalog.newCaseDoc", async (args) => {
    const caseId =
      typeof args === "string" ? args : (args as { caseId?: string } | undefined)?.caseId;
    const m = await getManifest();
    const target = (caseId ? m.cases.find((c) => c.id === caseId) : undefined) ?? m.cases[0];
    if (!target) return;
    const docId = await morph.documents.create(KIND_ID, target.shortTitle);
    await applyCaseToDoc(docId, target.id, false);
  });

  // Keep Gallery active selection in sync with document edits and workspace changes
  morph.document.onChange(() => {
    void morph.panels.update("hydro.case-catalog.gallery");
  });
  morph.documents.onWorkspaceChange(() => {
    void morph.panels.update("hydro.case-catalog.gallery");
  });

  morph.panels.register("hydro.case-catalog.gallery", {
    async render(ctx): Promise<UITree> {
      const m = await getManifest();
      const { category } = ctx.state(filterState);

      let activeCaseId = "";
      try {
        const activeId = await morph.documents.active();
        if (activeId) {
          const info = await morph.documents.info(activeId);
          if (info.kind === KIND_ID) {
            const doc = await morph.documents.get<HydroCaseDoc>(activeId);
            activeCaseId = doc.caseId;
          }
        }
      } catch {
        // ignore if no active doc yet
      }

      const filtered =
        category === "all" ? m.cases : m.cases.filter((c) => c.category === category);

      const items: ListItem[] = filtered.map((c) => {
        const badges: Badge[] = [];
        if (c.compareWith) {
          badges.push({ text: "A/B", variant: "pill", tone: "accent", tooltip: c.compareLabel });
        }
        if (c.optWallS && c.optWallS > 0) {
          badges.push({ text: "@grad", variant: "code", tone: "success" });
        }
        const runtimeStr =
          c.optWallS && c.optWallS > 0
            ? `${fmtTime(c.optWallS)}+${fmtTime(c.solveWallS)}`
            : fmtTime(c.solveWallS);
        return {
          id: c.id,
          label: c.shortTitle,
          selected: c.id === activeCaseId,
          secondary: runtimeStr,
          description: `${c.categoryLabel} · ${c.tableRow.keyResult}`,
          badges,
          actions: [
            ...(c.compareWith
              ? [
                  {
                    id: "open-split",
                    label: "Open A/B Side-by-Side",
                    icon: "view-columns",
                  },
                ]
              : []),
            {
              id: "new-doc",
              label: "Open in New Document",
              icon: "document-plus",
            },
          ],
        };
      });

      return [
        {
          type: "frame",
          padding: "small",
          gap: "small",
          header: [
            {
              type: "segmented",
              id: "catFilter",
              label: "Category",
              hideLabel: true,
              value: category,
              options: [
                { value: "all", label: `All (${m.cases.length})` },
                { value: "hullwave", label: "HullWave" },
                { value: "foils", label: "Foils" },
                { value: "vof", label: "CFD" },
              ],
            },
          ],
          children: [
            {
              type: "list",
              id: "caseList",
              label: "Hydrodynamics cases",
              selectable: true,
              items,
            },
          ],
        },
      ];
    },

    async onEvent(event: UIEvent, ctx): Promise<void> {
      if (event.kind === "change" && event.id === "catFilter") {
        ctx.setState(filterState, { category: String(event.value) });
        return;
      }
      if (event.kind === "select" && event.id === "caseList" && event.item) {
        await morph.commands.execute("hydro.case-catalog.selectCase", {
          caseId: event.item,
        });
        return;
      }
      if (event.kind === "click" && event.id === "open-split" && event.item) {
        await morph.commands.execute("hydro.case-catalog.selectCase", {
          caseId: event.item,
        });
        await morph.commands.execute("hydro.compare.openSplit");
        return;
      }
      if (event.kind === "click" && event.id === "new-doc" && event.item) {
        await morph.commands.execute("hydro.case-catalog.newCaseDoc", event.item);
      }
    },
  });

  // Honor initial URL deep links (?case=...&split=1) once the initial document exists
  void (async () => {
    try {
      const urlParams = await morph.ext.sdfRaymarch.initialUrlParams();
      if (!urlParams.caseId && !urlParams.split) return;
      const m = await getManifest();
      const docId = await ensureActiveHydroDoc();
      if (urlParams.caseId && m.cases.some((c) => c.id === urlParams.caseId)) {
        const cur = await morph.documents.get<HydroCaseDoc>(docId);
        if (cur.caseId !== urlParams.caseId) {
          await applyCaseToDoc(docId, urlParams.caseId, false);
        } else {
          const target = m.cases.find((c) => c.id === urlParams.caseId);
          if (target) await morph.documents.rename(docId, target.shortTitle);
        }
      }
      if (urlParams.split) {
        await morph.commands.execute("hydro.compare.openSplit");
      }
    } catch {
      // ignore startup deep-link errors
    }
  })();
}
