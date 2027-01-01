import type { MorphApi, SdfTransportSnapshot, UIEvent, UITree } from "@morphable/sdk";
import type { Document as HydroCaseDoc } from "@morphable/kinds/user/laminate/hydro-case";

export async function activate(morph: MorphApi): Promise<void> {
  let lastTransport: SdfTransportSnapshot = await morph.ext.sdfRaymarch.getTransport();

  await morph.ext.sdfRaymarch.onTransportChange((snap) => {
    lastTransport = snap;
    void morph.panels.update("hydro.playback.panel");
  });

  morph.commands.register("hydro.playback.togglePlay", async () => {
    const t = await morph.ext.sdfRaymarch.getTransport();
    if (t.isSpeedSweep) {
      lastTransport = await morph.ext.sdfRaymarch.setTransport({
        steadyMotion: !t.steadyMotion,
      });
    } else {
      lastTransport = await morph.ext.sdfRaymarch.setTransport({ playing: !t.playing });
    }
    await morph.panels.update("hydro.playback.panel");
  });

  morph.commands.register("hydro.playback.prevFrame", async () => {
    lastTransport = await morph.ext.sdfRaymarch.stepFrame(-1);
    await morph.panels.update("hydro.playback.panel");
  });

  morph.commands.register("hydro.playback.nextFrame", async () => {
    lastTransport = await morph.ext.sdfRaymarch.stepFrame(1);
    await morph.panels.update("hydro.playback.panel");
  });

  morph.panels.register("hydro.playback.panel", {
    async render(ctx): Promise<UITree> {
      if (!ctx.documentId) {
        return [{ type: "empty", text: "Open a Hydro Case to control playback." }];
      }
      const doc = await ctx.document<HydroCaseDoc>();
      const c = await morph.ext.sdfRaymarch.caseInfo(doc.caseId);
      const t = lastTransport;

      // Steady speed-sweep mode
      if (c.speedSweep && c.speedSweep.points.length >= 2) {
        const pts = c.speedSweep.points;
        const uMin = pts[0].speedMps;
        const uMax = pts[pts.length - 1].speedMps;
        const ev = await morph.ext.sdfRaymarch.evalSpeedSweep(c.id, doc.wakeSpeedMps);
        return [
          {
            type: "column",
            gap: "small",
            children: [
              {
                type: "row",
                gap: "small",
                align: "center",
                justify: "between",
                children: [
                  {
                    type: "button",
                    id: "togglePlay",
                    label: t.steadyMotion ? "Pause Motion" : "Move Forward",
                    icon: t.steadyMotion ? "pause" : "play",
                    variant: t.steadyMotion ? "primary" : "secondary",
                  },
                  {
                    type: "badge",
                    text: `${doc.wakeSpeedMps.toFixed(1)} m/s${ev ? ` · Fn ${ev.fn.toFixed(2)}` : ""}`,
                    variant: "code",
                  },
                ],
              },
              {
                type: "slider",
                id: "speedScrub",
                label: "Wake Speed",
                hideLabel: true,
                min: uMin,
                max: uMax,
                step: 0.1,
                bind: "/wakeSpeedMps",
              },
              {
                type: "row",
                gap: "small",
                wrap: true,
                children: pts.map((p) => ({
                  type: "button" as const,
                  id: `presetU:${p.speedMps}`,
                  label: `${p.speedMps}`,
                  variant:
                    Math.abs(doc.wakeSpeedMps - p.speedMps) < 0.08
                      ? ("primary" as const)
                      : ("secondary" as const),
                })),
              },
              ...(ev
                ? [
                    {
                      type: "text" as const,
                      variant: "mono" as const,
                      tone: "fg-secondary" as const,
                      text: `RT ${(ev.rtN / 1000).toFixed(2)} kN (${ev.peKw.toFixed(1)} kW) · Squat ${ev.sinkMm >= 0 ? "+" : ""}${ev.sinkMm.toFixed(1)} mm · Trim ${ev.trimDeg >= 0 ? "+" : ""}${ev.trimDeg.toFixed(2)}° · ${ev.dryPct.toFixed(0)}% dry`,
                    },
                  ]
                : []),
            ],
          },
        ];
      }

      // Transient 6-DOF / CFD mode
      const hasMulti = t.frameCount > 1 && t.duration > 1e-4;
      if (!hasMulti) {
        return [
          {
            type: "text",
            variant: "caption",
            tone: "fg-secondary",
            text: `Steady equilibrium case (${c.shortTitle}) — no time-stepped frames.`,
          },
        ];
      }

      const tMax = t.t0 + t.duration;
      const timeLabel =
        c.readoutKind === "prop"
          ? `Rev ${(t.simTime / 1.2).toFixed(2)} · ${t.frameIdx + 1}/${t.frameCount}`
          : `${t.simTime.toFixed(2)}s / ${tMax.toFixed(2)}s · ${t.frameIdx + 1}/${t.frameCount}`;

      return [
        {
          type: "column",
          gap: "small",
          children: [
            {
              type: "row",
              gap: "small",
              align: "center",
              justify: "between",
              children: [
                {
                  type: "row",
                  gap: "small",
                  align: "center",
                  children: [
                    {
                      type: "button",
                      id: "togglePlay",
                      label: t.playing ? "Pause" : "Play",
                      icon: t.playing ? "pause" : "play",
                      variant: t.playing ? "primary" : "secondary",
                    },
                    {
                      type: "button",
                      id: "prevFrame",
                      icon: "backward",
                      variant: "ghost",
                      tooltip: "Step back 1 CFD snapshot (Left Arrow)",
                    },
                    {
                      type: "button",
                      id: "nextFrame",
                      icon: "forward",
                      variant: "ghost",
                      tooltip: "Step forward 1 CFD snapshot (Right Arrow)",
                    },
                  ],
                },
                {
                  type: "badge",
                  text: timeLabel,
                  variant: "code",
                },
              ],
            },
            {
              type: "slider",
              id: "timeScrub",
              label: "Time",
              hideLabel: true,
              min: t.t0,
              max: tMax,
              step: Math.max(t.duration / 400, 0.005),
              value: Math.max(t.t0, Math.min(tMax, t.simTime)),
            },
            {
              type: "segmented",
              id: "playbackSpeed",
              label: "Playback speed",
              hideLabel: true,
              value: String(t.playbackSpeed),
              options: [
                { value: "0.25", label: "0.25×" },
                { value: "0.5", label: "0.5×" },
                { value: "1", label: "1×" },
                { value: "2", label: "2×" },
              ],
            },
            {
              type: "row",
              gap: "medium",
              wrap: true,
              children: [
                {
                  type: "switch",
                  id: "interpolate",
                  label: "Smooth 60 fps",
                  value: t.interpolate,
                },
                {
                  type: "switch",
                  id: "syncLocked",
                  label: "Sync A/B",
                  value: t.syncLocked,
                },
              ],
            },
          ],
        },
      ];
    },

    async onEvent(event: UIEvent, ctx): Promise<void> {
      if (event.kind === "click") {
        if (event.id === "togglePlay") {
          await morph.commands.execute("hydro.playback.togglePlay");
          return;
        }
        if (event.id === "prevFrame") {
          await morph.commands.execute("hydro.playback.prevFrame");
          return;
        }
        if (event.id === "nextFrame") {
          await morph.commands.execute("hydro.playback.nextFrame");
          return;
        }
        if (event.id.startsWith("presetU:") && ctx.documentId) {
          const u = Number(event.id.slice("presetU:".length));
          await morph.ext.sdfRaymarch.setTransport({ wakeSpeedMps: u });
          await morph.documents.transact<HydroCaseDoc>(ctx.documentId, `Set speed ${u} m/s`, (d) => {
            d.wakeSpeedMps = u;
          });
          return;
        }
      }
      if (event.kind === "change") {
        if (event.id === "speedScrub" && ctx.documentId) {
          const u = Number(event.value);
          await morph.ext.sdfRaymarch.setTransport({ wakeSpeedMps: u });
          await morph.documents.transact<HydroCaseDoc>(
            ctx.documentId,
            "Scrub wake speed",
            (d) => {
              d.wakeSpeedMps = u;
            },
            { phase: event.phase },
          );
          return;
        }
        if (event.id === "timeScrub") {
          lastTransport = await morph.ext.sdfRaymarch.setTransport({
            playing: false,
            simTime: Number(event.value),
          });
          await morph.panels.update("hydro.playback.panel");
          return;
        }
        if (event.id === "playbackSpeed") {
          lastTransport = await morph.ext.sdfRaymarch.setTransport({
            playbackSpeed: Number(event.value),
          });
          await morph.panels.update("hydro.playback.panel");
          return;
        }
        if (event.id === "interpolate") {
          lastTransport = await morph.ext.sdfRaymarch.setTransport({
            interpolate: Boolean(event.value),
          });
          await morph.panels.update("hydro.playback.panel");
          return;
        }
        if (event.id === "syncLocked") {
          lastTransport = await morph.ext.sdfRaymarch.setTransport({
            syncLocked: Boolean(event.value),
          });
          await morph.panels.update("hydro.playback.panel");
        }
      }
    },
  });
}
