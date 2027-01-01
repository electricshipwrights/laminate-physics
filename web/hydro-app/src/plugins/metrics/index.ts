import type { MorphApi, TableRow, UIEvent, UITree } from "@morphable/sdk";
import type { Document as HydroCaseDoc } from "@morphable/kinds/user/laminate/hydro-case";

function fmtTime(sec: number | undefined): string {
  if (typeof sec !== "number" || !Number.isFinite(sec) || sec <= 0) return "—";
  if (sec < 1.0) return `${Math.round(sec * 1000)} ms`;
  if (sec < 10.0) return `${sec.toFixed(2)} s`;
  return `${sec.toFixed(1)} s`;
}

function fmtSize(bytes: number | undefined): string {
  if (typeof bytes !== "number" || !Number.isFinite(bytes)) return "—";
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export function activate(morph: MorphApi): void {
  morph.panels.register("hydro.metrics.detail", {
    async render(ctx): Promise<UITree> {
      if (!ctx.documentId) {
        return [{ type: "empty", text: "Open a Hydro Case to view solver metrics and CLI repro." }];
      }
      const doc = await ctx.document<HydroCaseDoc>();
      const [c, m] = await Promise.all([
        morph.ext.sdfRaymarch.caseInfo(doc.caseId),
        morph.ext.sdfRaymarch.manifest(),
      ]);

      const hasOpt = typeof c.optWallS === "number" && c.optWallS > 0;
      const runtimeItems: { label: string; value: string }[] = [];
      if (hasOpt) {
        runtimeItems.push({
          label: c.optLabel ?? "@grad optimization",
          value: fmtTime(c.optWallS),
        });
      }
      runtimeItems.push({
        label: hasOpt ? (c.simLabel ?? "Final simulation") : "Simulation runtime",
        value: fmtTime(c.solveWallS),
      });
      if (c.runtimeNote) {
        runtimeItems.push({ label: "Breakdown", value: c.runtimeNote });
      } else if (c.simDurationS && c.simDurationS > 0) {
        const ratio = c.solveWallS > 0 ? c.simDurationS / c.solveWallS : 0;
        const speedStr =
          ratio >= 1
            ? `${ratio.toFixed(1)}× realtime`
            : ratio > 0
              ? `${(1 / ratio).toFixed(1)}× slower than realtime`
              : "";
        runtimeItems.push({
          label: "Simulated time",
          value: `${c.simDurationS.toFixed(2)} s${speedStr ? ` (${speedStr})` : ""}`,
        });
      }
      if (c.tankWidthM && c.tankWidthM > 0) {
        runtimeItems.push({ label: "Tank width", value: `${c.tankWidthM.toFixed(1)} m` });
      }
      runtimeItems.push({ label: "Hardware", value: m.backend });

      const metricItems = [
        ...c.metrics,
        ...(c.brick
          ? [
              {
                label: "SDF brick / trace",
                value: `${c.brick.dims.join("×")} (h = ${c.brick.spacing_mm} mm, ${fmtSize(c.brick.bytes_gz)} gz) · trace ${fmtSize(c.bytesGz)} gz`,
              },
            ]
          : []),
      ];

      return [
        {
          type: "column",
          gap: "medium",
          children: [
            {
              type: "row",
              gap: "small",
              align: "center",
              wrap: true,
              children: [
                { type: "text", variant: "heading", text: c.title },
                { type: "badge", text: c.categoryLabel, variant: "pill", tone: "accent" },
                { type: "badge", text: c.solver, variant: "code" },
              ],
            },
            { type: "text", variant: "body", text: c.summary },
            {
              type: "group",
              label: "Runtime & Compute",
              variant: "box",
              children: [{ type: "details", items: runtimeItems }],
            },
            {
              type: "group",
              label: "Hydrodynamic Results",
              variant: "box",
              children: [{ type: "details", items: metricItems }],
            },
            {
              type: "group",
              label: "Reproduce Locally with lamx",
              variant: "section",
              actions: [
                {
                  type: "button",
                  id: "copyRepro",
                  label: "Copy command",
                  icon: "clipboard-document",
                  variant: "secondary",
                },
              ],
              children: [
                {
                  type: "text",
                  variant: "code",
                  text: c.reproCommand,
                },
              ],
            },
          ],
        },
      ];
    },

    async onEvent(event: UIEvent, ctx): Promise<void> {
      if (event.kind === "click" && event.id === "copyRepro" && ctx.documentId) {
        const doc = await ctx.document<HydroCaseDoc>();
        const c = await morph.ext.sdfRaymarch.caseInfo(doc.caseId);
        const ok = await morph.ext.sdfRaymarch.copyText(c.reproCommand);
        await morph.ui.toast(
          ok ? "Copied lamx command to clipboard" : "Clipboard unavailable in this browser context",
          ok ? "success" : "warning",
        );
      }
    },
  });

  morph.panels.register("hydro.metrics.allRuns", {
    async render(): Promise<UITree> {
      const m = await morph.ext.sdfRaymarch.manifest();
      const rows: TableRow[] = m.cases.map((c) => {
        const brick = m.bricks[c.brickId];
        const runtime =
          c.optWallS && c.optWallS > 0
            ? `${fmtTime(c.optWallS)} opt · ${fmtTime(c.solveWallS)} sim`
            : fmtTime(c.solveWallS);
        return {
          id: c.id,
          cells: [
            [
              {
                type: "button",
                id: "loadCase",
                label: c.shortTitle,
                variant: "link",
              },
            ],
            c.solver,
            c.tableRow.geometry,
            c.tableRow.regime,
            c.tableRow.keyResult,
            runtime,
            fmtSize((brick?.bytes_gz ?? 0) + c.bytesGz),
          ],
        };
      });

      return [
        {
          type: "column",
          gap: "small",
          children: [
            {
              type: "text",
              variant: "caption",
              tone: "fg-secondary",
              text: `${m.cases.length} precomputed Laminate Physics runs (${m.backend}). Click any case name to load it in the 3D Raymarcher.`,
            },
            {
              type: "table",
              label: "All precomputed runs",
              columns: [
                "Case",
                "Solver",
                "Geometry",
                "Regime",
                "Key result",
                "Solve time",
                "Size (gz)",
              ],
              rows,
            },
          ],
        },
      ];
    },

    async onEvent(event: UIEvent): Promise<void> {
      if (event.kind === "click" && event.id === "loadCase" && event.item) {
        await morph.commands.execute("hydro.case-catalog.selectCase", {
          caseId: event.item,
        });
      }
    },
  });
}
