import type { PluginPackage } from "@morphable/core";
import type { PluginManifest } from "@morphable/sdk";

import caseCatalogManifest from "./case-catalog/manifest.json";
import caseCatalogSource from "./case-catalog/index.ts?raw";

import viewportManifest from "./viewport/manifest.json";
import viewportSource from "./viewport/index.ts?raw";

import inspectorManifest from "./inspector/manifest.json";
import inspectorSource from "./inspector/index.ts?raw";

import playbackManifest from "./playback/manifest.json";
import playbackSource from "./playback/index.ts?raw";

import telemetryManifest from "./telemetry/manifest.json";
import telemetryView from "./telemetry/view.ts?raw";

import metricsManifest from "./metrics/manifest.json";
import metricsSource from "./metrics/index.ts?raw";

import compareManifest from "./compare/manifest.json";
import compareSource from "./compare/index.ts?raw";
import compareView from "./compare/compare-view.ts?raw";

export const caseCatalogPlugin: PluginPackage = {
  manifest: caseCatalogManifest as PluginManifest,
  source: caseCatalogSource,
};

export const viewportPlugin: PluginPackage = {
  manifest: viewportManifest as PluginManifest,
  source: viewportSource,
};

export const inspectorPlugin: PluginPackage = {
  manifest: inspectorManifest as PluginManifest,
  source: inspectorSource,
};

export const playbackPlugin: PluginPackage = {
  manifest: playbackManifest as PluginManifest,
  source: playbackSource,
};

export const telemetryPlugin: PluginPackage = {
  manifest: telemetryManifest as PluginManifest,
  files: { "view.ts": telemetryView },
};

export const metricsPlugin: PluginPackage = {
  manifest: metricsManifest as PluginManifest,
  source: metricsSource,
};

export const comparePlugin: PluginPackage = {
  manifest: compareManifest as PluginManifest,
  source: compareSource,
  files: { "compare-view.ts": compareView },
};

/** All 7 Hydrodynamics workspace plugins in dependency order (`hydro.case-catalog` first). */
export const hydroPlugins: PluginPackage[] = [
  caseCatalogPlugin,
  viewportPlugin,
  inspectorPlugin,
  playbackPlugin,
  telemetryPlugin,
  metricsPlugin,
  comparePlugin,
];
