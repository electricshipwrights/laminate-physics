import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import {
  buildLayout,
  createMorphable,
  type TrustedPluginDefinition,
} from "@morphable/core";
import { sdfRaymarchExtension } from "./sdf-raymarch-ext";
import { hydroPlugins } from "./plugins";
import "./index.css";

const sdfRaymarchExt = sdfRaymarchExtension();

const DOC_LINKS: { id: string; title: string; href: string }[] = [
  { id: "hydro.docs.results", title: "Results Gallery (results.html)", href: "results.html" },
  { id: "hydro.docs.overview", title: "Overview (index.html)", href: "index.html" },
  { id: "hydro.docs.solvers", title: "Capabilities (solvers.html)", href: "solvers.html" },
  { id: "hydro.docs.lamx", title: "CLI & Workflows (lamx.html)", href: "lamx.html" },
  { id: "hydro.docs.validation", title: "V&V Suites (validation.html)", href: "validation.html" },
  { id: "hydro.docs.scorecard", title: "Scorecard (scorecard.html)", href: "scorecard.html" },
  { id: "hydro.docs.sdf", title: "SDF Bricks (sdf-brick.html)", href: "sdf-brick.html" },
];

const docsNavPlugin: TrustedPluginDefinition = {
  manifest: {
    id: "hydro.docs-nav",
    name: "Laminate Docs Navigation",
    version: "1.0.0",
    description: "Links back to the Laminate Physics documentation pages.",
    activation: "onStartup",
    contributes: {
      commands: DOC_LINKS.map((l) => ({
        id: l.id,
        title: l.title,
        icon: "book-open",
      })),
      menus: {
        create: [{ id: "docs", label: "Docs", order: 95 }],
        items: DOC_LINKS.map((l, i) => ({
          menu: "docs",
          command: l.id,
          group: "1_pages",
          order: i + 1,
        })),
      },
    },
  },
  activate(morph) {
    for (const l of DOC_LINKS) {
      morph.commands.register(l.id, () => {
        window.location.href = l.href;
      });
    }
  },
};

const defaultLayout = buildLayout({
  direction: "row",
  children: [
    {
      panels: ["hydro.case-catalog.gallery", "documents"],
      active: "hydro.case-catalog.gallery",
      size: 21,
    },
    {
      direction: "column",
      size: 56,
      children: [
        { panels: ["hydro.viewport.main"], size: 66 },
        {
          panels: [
            "hydro.telemetry.chart",
            "hydro.compare.delta",
            "hydro.metrics.detail",
            "hydro.metrics.allRuns",
          ],
          active: "hydro.telemetry.chart",
          size: 34,
        },
      ],
    },
    {
      direction: "column",
      size: 23,
      children: [
        { panels: ["properties"], size: 58 },
        {
          panels: ["hydro.playback.panel", "chat", "history", "json-editor"],
          active: "hydro.playback.panel",
          size: 42,
        },
      ],
    },
  ],
});

const App = createMorphable({
  name: "Laminate Physics — Hydrodynamics Workspace",
  storagePrefix: "laminate-hydro-workspace-v1",
  kinds: [],
  defaultKind: "user/laminate/hydro-case",
  extensions: [sdfRaymarchExt],
  trustedPlugins: [docsNavPlugin],
  bundledPlugins: hydroPlugins,
  defaultLayout,
  llm: {
    appDescription:
      "Laminate Physics Hydrodynamics Workspace: an interactive WebGL2 SDF raymarching studio for 11 precomputed marine hydrodynamics runs (HullWave Kelvin wakes, @grad bulbous-bow & hydrofoil optimization, 6-DOF seakeeping, VP1304 propeller+rudder polar, and two-phase VOF CFD).",
    examplePrompts: [
      "Build a plugin panel showing power savings (kW and %) between baseline Nootka and the @grad bulb across 3–8 m/s",
      "Add a Froude-number calculator panel for the active hydro case",
      "Create a plugin command that exports the active 6-DOF heave/pitch/roll trace as CSV",
    ],
    examplePlugins: [],
  },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
