import fs from "node:fs";
import path from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import { defineConfig, defaultClientConditions, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { morphable } from "@morphable/core/vite";

const DOCS_DIR = path.resolve(import.meta.dirname, "../../docs");
const RESULTS_DATA_DIR = path.join(DOCS_DIR, "results-data");
const SDF_RAYMARCH_DIR = path.resolve(import.meta.dirname, "../sdf-raymarch/src");
const MORPHABLE_ROOT = path.resolve(import.meta.dirname, "../../../morphable-ui");

const MIME: Record<string, string> = {
  ".json": "application/json; charset=utf-8",
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".bin": "application/octet-stream",
  ".gz": "application/octet-stream",
  ".svg": "image/svg+xml",
  ".png": "image/png",
};

function resultsDataMiddleware() {
  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = req.url ?? "";
    const pathname = rawUrl.split("?")[0] ?? "";
    if (!pathname.startsWith("/results-data/")) return next();
    const rel = pathname.slice("/results-data/".length);
    const full = path.resolve(RESULTS_DATA_DIR, rel);
    if (!full.startsWith(RESULTS_DATA_DIR + path.sep) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
      res.statusCode = 404;
      res.end("Not found");
      return;
    }
    const ext = path.extname(full).toLowerCase();
    res.statusCode = 200;
    res.setHeader("Content-Type", MIME[ext] ?? "application/octet-stream");
    fs.createReadStream(full).pipe(res);
  };
}

function serveResultsData(): Plugin {
  return {
    name: "laminate-hydro-results-data",
    configureServer(server) {
      server.middlewares.use(resultsDataMiddleware());
    },
    configurePreviewServer(server) {
      server.middlewares.use(resultsDataMiddleware());
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss(), morphable(), serveResultsData()],
  resolve: {
    conditions: ["@morphable/source", ...defaultClientConditions],
    dedupe: ["react", "react-dom", "zod", "dockview-react"],
    alias: {
      "@sdf-raymarch": SDF_RAYMARCH_DIR,
    },
  },
  server: {
    fs: {
      allow: [
        path.resolve(import.meta.dirname, ".."),
        DOCS_DIR,
        MORPHABLE_ROOT,
      ],
    },
  },
  build: {
    outDir: DOCS_DIR,
    emptyOutDir: false,
    assetsDir: "hydro-app-assets",
    rollupOptions: {
      input: {
        results: path.resolve(import.meta.dirname, "results.html"),
      },
    },
  },
});
