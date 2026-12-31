import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

interface JsonSchema {
	definitions?: Record<string, unknown>;
	$defs?: Record<string, unknown>;
	[key: string]: unknown;
}

interface StepVariant {
	properties?: {
		op?: { enum?: string[]; const?: string };
		[key: string]: unknown;
	};
	description?: string;
	[key: string]: unknown;
}

interface FileSig {
	mtimeMs: number;
	size: number;
}

let cachedWorkflowSchema: JsonSchema | null = null;

function isUnsupportedFlagError(stderr: string): boolean {
	const lc = stderr.toLowerCase();
	return (
		lc.includes("unexpected argument") ||
		lc.includes("unrecognized") ||
		lc.includes("unknown argument") ||
		lc.includes("wasn't expected")
	);
}

async function loadWorkflowSchemaFallback(cwd: string, signal?: AbortSignal): Promise<JsonSchema> {
	if (cachedWorkflowSchema) return cachedWorkflowSchema;
	const res = await runCommand("lamx", ["schema", "workflow"], cwd, signal);
	if (signal?.aborted) {
		throw new Error("Aborted");
	}
	if (res.code !== 0) {
		throw new Error(res.stderr.trim() || `lamx schema workflow failed with exit ${res.code}`);
	}
	cachedWorkflowSchema = JSON.parse(res.stdout) as JsonSchema;
	return cachedWorkflowSchema;
}

function getStepVariants(schema: JsonSchema): Array<{ op: string; variant: StepVariant }> {
	const defs = (schema.definitions ?? schema.$defs ?? {}) as Record<string, unknown>;
	const ws = defs.WorkflowStep as { oneOf?: StepVariant[]; anyOf?: StepVariant[] } | undefined;
	const variants = ws?.oneOf ?? ws?.anyOf ?? [];
	const out: Array<{ op: string; variant: StepVariant }> = [];
	for (const v of variants) {
		const opProp = v.properties?.op;
		const op = opProp?.const ?? opProp?.enum?.[0];
		if (typeof op === "string") {
			out.push({ op, variant: v });
		}
	}
	return out;
}

function collectReferencedDefs(
	node: unknown,
	allDefs: Record<string, unknown>,
	collected: Record<string, unknown>,
): void {
	if (!node || typeof node !== "object") return;
	if (Array.isArray(node)) {
		for (const item of node) collectReferencedDefs(item, allDefs, collected);
		return;
	}
	const obj = node as Record<string, unknown>;
	if (typeof obj.$ref === "string") {
		const match = obj.$ref.match(/^#\/(?:definitions|\$defs)\/(.+)$/);
		if (match) {
			const name = match[1];
			if (!(name in collected) && name in allDefs) {
				collected[name] = allDefs[name];
				collectReferencedDefs(allDefs[name], allDefs, collected);
			}
		}
	}
	for (const val of Object.values(obj)) {
		collectReferencedDefs(val, allDefs, collected);
	}
}

function summarizeValue(val: unknown, depth = 0): unknown {
	if (val === null || val === undefined) return val;
	if (typeof val === "string") {
		return val.length > 1500 ? `${val.slice(0, 1500)}… [truncated ${val.length} chars]` : val;
	}
	if (typeof val !== "object") return val;
	if (Array.isArray(val)) {
		if (val.length > 24 && val.every((x) => typeof x === "number")) {
			let min = Infinity;
			let max = -Infinity;
			for (const n of val as number[]) {
				if (n < min) min = n;
				if (n > max) max = n;
			}
			return {
				_truncated_numbers: true,
				len: val.length,
				min,
				max,
				first: val.slice(0, 3),
				last: val.slice(-3),
			};
		}
		if (val.length > 30) {
			return [
				...val.slice(0, 10).map((x) => summarizeValue(x, depth + 1)),
				`… [${val.length - 15} items omitted]`,
				...val.slice(-5).map((x) => summarizeValue(x, depth + 1)),
			];
		}
		return val.map((x) => summarizeValue(x, depth + 1));
	}
	if (depth > 8) return "[max depth]";
	const out: Record<string, unknown> = {};
	for (const [k, v] of Object.entries(val as Record<string, unknown>)) {
		out[k] = summarizeValue(v, depth + 1);
	}
	return out;
}

function collectPngPathsFromJson(node: unknown, outDir: string, found: Set<string>, depth = 0): void {
	if (!node || depth > 8) return;
	if (typeof node === "string") {
		if (node.toLowerCase().endsWith(".png")) {
			const resolved = path.isAbsolute(node) ? node : path.resolve(outDir, node);
			if (fs.existsSync(resolved)) {
				found.add(resolved);
			}
		}
		return;
	}
	if (Array.isArray(node)) {
		for (const item of node) collectPngPathsFromJson(item, outDir, found, depth + 1);
		return;
	}
	if (typeof node === "object") {
		for (const val of Object.values(node as Record<string, unknown>)) {
			collectPngPathsFromJson(val, outDir, found, depth + 1);
		}
	}
}

function listFilesWithSig(dir: string): Map<string, FileSig> {
	const result = new Map<string, FileSig>();
	if (!fs.existsSync(dir)) return result;
	const walk = (d: string, depth: number) => {
		if (depth > 3) return;
		for (const entry of fs.readdirSync(d, { withFileTypes: true })) {
			const full = path.join(d, entry.name);
			if (entry.isDirectory()) {
				walk(full, depth + 1);
			} else if (entry.isFile()) {
				try {
					const st = fs.statSync(full);
					result.set(full, { mtimeMs: st.mtimeMs, size: st.size });
				} catch {
					// ignore transient files
				}
			}
		}
	};
	walk(dir, 0);
	return result;
}

function runCommand(
	cmd: string,
	args: string[],
	cwd: string,
	signal?: AbortSignal,
	onStderrChunk?: (chunk: string) => void,
): Promise<{ code: number; stdout: string; stderr: string; aborted: boolean }> {
	return new Promise((resolve, reject) => {
		const child = spawn(cmd, args, { cwd, stdio: ["ignore", "pipe", "pipe"] });
		let stdout = "";
		let stderr = "";
		let aborted = false;
		const onAbort = () => {
			aborted = true;
			child.kill("SIGTERM");
		};
		if (signal) {
			if (signal.aborted) {
				aborted = true;
				child.kill("SIGTERM");
			} else {
				signal.addEventListener("abort", onAbort, { once: true });
			}
		}
		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (d: string) => {
			stdout += d;
		});
		child.stderr.on("data", (d: string) => {
			stderr += d;
			onStderrChunk?.(d);
		});
		child.on("error", (err) => {
			signal?.removeEventListener("abort", onAbort);
			reject(err);
		});
		child.on("close", (code) => {
			signal?.removeEventListener("abort", onAbort);
			resolve({ code: code ?? 1, stdout, stderr, aborted });
		});
	});
}

export default function (pi: ExtensionAPI) {
	pi.registerTool({
		name: "lamx_op_schema",
		label: "lamx op schema",
		description:
			"Look up the compact JSON Schema (~1 KB) for one lamx workflow.toml op, or list/search all workflow ops. Always use this instead of running `lamx schema workflow` in bash (which is ~113 KB).",
		parameters: Type.Object({
			op: Type.Optional(
				Type.String({
					description:
						"Exact op name, e.g. 'cad.import', 'hull.solve', 'hullwave.steady', 'interfoam.tank', 'render.sdf'.",
				}),
			),
			search: Type.Optional(
				Type.String({
					description:
						"Optional substring filter to search op names and descriptions when you do not know the exact op name.",
				}),
			),
		}),
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const target = params.op?.trim();
			if (target) {
				// Prefer native `lamx schema workflow --op <op>` when available.
				const native = await runCommand("lamx", ["schema", "workflow", "--op", target], ctx.cwd, signal);
				if (native.aborted || signal?.aborted) {
					return {
						isError: true,
						content: [{ type: "text", text: "Aborted lamx_op_schema lookup." }],
						details: { op: target, aborted: true },
					};
				}
				if (native.code === 0 && native.stdout.trim()) {
					return {
						content: [{ type: "text", text: native.stdout.trim() }],
						details: { op: target, source: "native" },
					};
				}
				if (!isUnsupportedFlagError(native.stderr)) {
					return {
						isError: true,
						content: [
							{
								type: "text",
								text: (native.stderr || native.stdout || `lamx schema workflow --op ${target} failed`).trim(),
							},
						],
						details: { op: target, exitCode: native.code },
					};
				}

				// Fallback for older `lamx` binaries without `--op`.
				const schema = await loadWorkflowSchemaFallback(ctx.cwd, signal);
				const variants = getStepVariants(schema);
				const defsKey = schema.definitions ? "definitions" : "$defs";
				const allDefs = (schema.definitions ?? schema.$defs ?? {}) as Record<string, unknown>;
				const found = variants.find((v) => v.op === target);
				if (!found) {
					const targetLc = target.toLowerCase();
					const suggestions = variants
						.filter((v) => {
							const opLc = v.op.toLowerCase();
							return (
								opLc.includes(targetLc) ||
								targetLc.split(".").some((p) => p && opLc.includes(p))
							);
						})
						.map((v) => v.op);
					return {
						isError: true,
						content: [
							{
								type: "text",
								text: `Unknown lamx workflow op "${target}".${
									suggestions.length
										? ` Closest matches: ${suggestions.join(", ")}`
										: ` Available ops: ${variants.map((v) => v.op).join(", ")}`
								}`,
							},
						],
						details: { op: target, suggestions },
					};
				}
				const referencedDefs: Record<string, unknown> = {};
				collectReferencedDefs(found.variant, allDefs, referencedDefs);
				const payload: Record<string, unknown> = {
					op: found.op,
					schema: found.variant,
				};
				if (Object.keys(referencedDefs).length > 0) {
					payload[defsKey] = referencedDefs;
				}
				return {
					content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
					details: { op: found.op, source: "fallback" },
				};
			}

			// List or search ops (prefer native `--list-ops`).
			let ops: Array<{ op: string; description: string }> | null = null;
			const nativeList = await runCommand(
				"lamx",
				["--json", "schema", "workflow", "--list-ops"],
				ctx.cwd,
				signal,
			);
			if (nativeList.aborted || signal?.aborted) {
				return {
					isError: true,
					content: [{ type: "text", text: "Aborted lamx_op_schema list." }],
					details: { aborted: true },
				};
			}
			if (nativeList.code === 0 && nativeList.stdout.trim()) {
				try {
					const parsed = JSON.parse(nativeList.stdout) as {
						ops?: Array<{ op: string; description?: string }>;
					};
					if (Array.isArray(parsed.ops)) {
						ops = parsed.ops.map((item) => ({
							op: item.op,
							description: item.description ?? "",
						}));
					}
				} catch {
					// fall through if unexpected output
				}
			} else if (!isUnsupportedFlagError(nativeList.stderr)) {
				return {
					isError: true,
					content: [
						{
							type: "text",
							text: (nativeList.stderr || nativeList.stdout || "lamx schema workflow --list-ops failed").trim(),
						},
					],
					details: { exitCode: nativeList.code },
				};
			}

			if (!ops) {
				const schema = await loadWorkflowSchemaFallback(ctx.cwd, signal);
				ops = getStepVariants(schema).map((v) => ({
					op: v.op,
					description: (v.variant.description ?? "").split("\n")[0]?.trim() ?? "",
				}));
			}

			const query = params.search?.trim().toLowerCase();
			const filtered = query
				? ops.filter(
						(item) =>
							item.op.toLowerCase().includes(query) || item.description.toLowerCase().includes(query),
				  )
				: ops;

			const lines = filtered.map((item) =>
				item.description ? `- ${item.op}: ${item.description}` : `- ${item.op}`,
			);
			return {
				content: [
					{
						type: "text",
						text:
							lines.length > 0
								? `lamx workflow ops (${lines.length}/${ops.length}):\n${lines.join("\n")}`
								: `No lamx workflow ops matched "${params.search}".`,
					},
				],
				details: { count: lines.length },
			};
		},
	});

	pi.registerTool({
		name: "lamx_guide",
		label: "lamx guide",
		description:
			"Read the built-in lamx guide for a specific solver domain (workflow, cad, hydro, hull, sdf, hullwave, foil, prop, self-prop, seakeeping, les, interfoam, validate, render, serve, view).",
		parameters: Type.Object({
			topic: Type.String({
				description:
					"Topic name: workflow | cad | hydro | hull | sdf | hullwave | foil | prop | self-prop | seakeeping | les | interfoam | validate | render | serve | view",
			}),
		}),
		async execute(_toolCallId, params, signal, _onUpdate, ctx) {
			const topic = params.topic.trim();
			const res = await runCommand("lamx", ["guide", topic], ctx.cwd, signal);
			if (res.aborted || signal?.aborted) {
				return {
					isError: true,
					content: [{ type: "text", text: `Aborted lamx guide ${topic}.` }],
					details: { topic, aborted: true },
				};
			}
			if (res.code !== 0) {
				return {
					isError: true,
					content: [{ type: "text", text: `lamx guide ${topic} failed:\n${res.stderr || res.stdout}` }],
					details: { topic, exitCode: res.code },
				};
			}
			return {
				content: [{ type: "text", text: res.stdout }],
				details: { topic, bytes: res.stdout.length },
			};
		},
	});

	pi.registerTool({
		name: "lamx_workflow",
		label: "lamx workflow",
		description:
			"Write a workflow.toml to out_dir, validate it with `lamx run --dry-run` first, and (unless dry_run=true) execute it with `lamx --json run`. Returns a compact JSON summary plus paths to any generated PNG renders so you can visually inspect them with `read`.",
		parameters: Type.Object({
			toml: Type.String({ description: "Complete workflow.toml content." }),
			out_dir: Type.String({ description: "Output directory for the workflow file and generated artifacts." }),
			dry_run: Type.Optional(
				Type.Boolean({ description: "If true, stop after `--dry-run` validation without executing kernels." }),
			),
			filename: Type.Optional(
				Type.String({
					description: "Plain TOML filename inside out_dir (no path separators; default: 'study.workflow.toml').",
				}),
			),
		}),
		async execute(_toolCallId, params, signal, onUpdate, ctx) {
			const outDir = path.resolve(ctx.cwd, params.out_dir);
			const filename = params.filename?.trim() || "study.workflow.toml";
			if (
				path.basename(filename) !== filename ||
				filename === "." ||
				filename === ".." ||
				filename.includes("/") ||
				filename.includes("\\")
			) {
				return {
					isError: true,
					content: [
						{
							type: "text",
							text: `Invalid filename "${filename}": must be a plain filename inside out_dir without path separators or '..'.`,
						},
					],
					details: { filename },
				};
			}

			fs.mkdirSync(outDir, { recursive: true });
			const workflowPath = path.join(outDir, filename);
			fs.writeFileSync(workflowPath, params.toml, "utf8");

			onUpdate?.({
				content: [{ type: "text", text: `Validating ${workflowPath} (--dry-run)...` }],
				details: { stage: "dry-run", workflowPath },
			});

			const dry = await runCommand(
				"lamx",
				["run", workflowPath, "--out-dir", outDir, "--dry-run"],
				ctx.cwd,
				signal,
			);
			if (dry.aborted || signal?.aborted) {
				return {
					isError: true,
					content: [{ type: "text", text: `Aborted dry-run validation for ${workflowPath}.` }],
					details: { stage: "dry-run", aborted: true, workflowPath },
				};
			}
			if (dry.code !== 0) {
				return {
					isError: true,
					content: [
						{
							type: "text",
							text: `Dry-run validation failed for ${workflowPath} (exit ${dry.code}):\n${dry.stderr}\n${dry.stdout}`.trim(),
						},
					],
					details: { stage: "dry-run", exitCode: dry.code, workflowPath },
				};
			}

			if (params.dry_run) {
				return {
					content: [
						{
							type: "text",
							text: `Dry-run passed for ${workflowPath}:\n${dry.stdout || dry.stderr}`.trim(),
						},
					],
					details: { stage: "dry-run", workflowPath, ok: true },
				};
			}

			const beforeFiles = listFilesWithSig(outDir);
			onUpdate?.({
				content: [{ type: "text", text: `Dry-run passed. Executing ${workflowPath} in ${outDir}...` }],
				details: { stage: "run", workflowPath, outDir },
			});

			const run = await runCommand(
				"lamx",
				["--json", "run", workflowPath, "--out-dir", outDir],
				ctx.cwd,
				signal,
				(chunk) => {
					const lines = chunk
						.split("\n")
						.map((l) => l.trim())
						.filter(Boolean);
					if (lines.length > 0) {
						onUpdate?.({
							content: [{ type: "text", text: `Running lamx: ${lines[lines.length - 1]}` }],
							details: { stage: "run", workflowPath, outDir },
						});
					}
				},
			);

			if (run.aborted || signal?.aborted) {
				return {
					isError: true,
					content: [{ type: "text", text: `Aborted lamx run for ${workflowPath}.` }],
					details: { stage: "run", aborted: true, workflowPath },
				};
			}
			if (run.code !== 0) {
				return {
					isError: true,
					content: [
						{
							type: "text",
							text: `lamx run failed (exit ${run.code}) for ${workflowPath}:\n${run.stderr}\n${run.stdout.slice(0, 4000)}`.trim(),
						},
					],
					details: { stage: "run", exitCode: run.code, workflowPath },
				};
			}

			const rawResultPath = path.join(outDir, "run_result.json");
			fs.writeFileSync(rawResultPath, run.stdout, "utf8");

			let parsedJson: unknown = null;
			let summaryText: string;
			try {
				parsedJson = JSON.parse(run.stdout);
				summaryText = JSON.stringify(summarizeValue(parsedJson), null, 2);
				if (summaryText.length > 16000) {
					summaryText = `${summaryText.slice(0, 16000)}\n… [truncated; full JSON saved at ${rawResultPath}]`;
				}
			} catch {
				summaryText =
					run.stdout.length > 8000
						? `${run.stdout.slice(0, 8000)}\n… [truncated; full output saved at ${rawResultPath}]`
						: run.stdout;
			}

			const afterFiles = listFilesWithSig(outDir);
			const updatedFiles: string[] = [];
			for (const [file, sig] of afterFiles.entries()) {
				const prev = beforeFiles.get(file);
				if (prev === undefined || sig.mtimeMs > prev.mtimeMs || sig.size !== prev.size) {
					if (file !== workflowPath && file !== rawResultPath) {
						updatedFiles.push(file);
					}
				}
			}
			updatedFiles.sort();

			const pngSet = new Set<string>(updatedFiles.filter((f) => f.toLowerCase().endsWith(".png")));
			if (parsedJson) {
				collectPngPathsFromJson(parsedJson, outDir, pngSet);
			}
			const pngFiles = [...pngSet].sort();

			const parts = [
				`Workflow succeeded: ${workflowPath}`,
				`Full JSON result: ${rawResultPath}`,
				"",
				summaryText,
			];
			if (updatedFiles.length > 0) {
				parts.push("", `Generated artifacts (${updatedFiles.length}):`, ...updatedFiles.map((f) => `- ${f}`));
			}
			if (pngFiles.length > 0) {
				parts.push(
					"",
					`PNG renders (${pngFiles.length}) — call \`read\` on these paths to visually inspect them:`,
					...pngFiles.map((f) => `- ${f}`),
				);
			}
			if (run.stderr.trim()) {
				const errTail = run.stderr.trim().split("\n").slice(-15).join("\n");
				parts.push("", "stderr (tail):", errTail);
			}

			return {
				content: [{ type: "text", text: parts.join("\n") }],
				details: {
					workflowPath,
					outDir,
					rawResultPath,
					artifactCount: updatedFiles.length,
					pngFiles,
				},
			};
		},
	});
}
