export const SDF_RAYMARCH_LLM_NOTES = `
## WebGL2 SDF Raymarcher Extension (\`sdfRaymarch\`)

List \`"sdfRaymarch"\` in \`requires.extensions\` to render live WebGL2 Format-v2 SDF bricks, 6-DOF seakeeping traces, dynamic wave heightfields, 3D volumetric wake fields, foil tip-vortex ribbons, and propeller inflow/wash + spade rudder visualizations.

- Use the declarative \`{ type: "sdfViewport", id, caseId, ... }\` node inside a panel to embed a full WebGL2 raymarcher without writing any WebGL code. Multiple open \`sdfViewport\` panels automatically synchronize camera orbit/pan/zoom, playback time, wake speed, and helm angle when \`syncLocked\` is enabled.
- Plugins run in isolated origins and must never \`fetch("./results-data/...")\` directly. Always query case metadata, trace time-series, speed-sweep drag curves, and 3D rudder polars through \`morph.ext.sdfRaymarch.manifest()\`, \`.caseInfo(caseId)\`, \`.traceSeries(caseId)\`, \`.evalSpeedSweep(caseId, u)\`, and \`.evalRudderPolar(caseId, deg)\`.
- Use \`morph.ext.sdfRaymarch.setTransport(...)\`, \`.stepFrame(delta)\`, \`.setCameraPreset(...)\`, and \`.onTransportChange(cb)\` to coordinate playback timelines, interactive telemetry scrubbing, and A/B comparisons.
`;
