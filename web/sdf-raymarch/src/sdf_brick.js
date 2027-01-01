// Format-v2 two-level SDFBrick loader, validator, reference C1 quadratic B-spline evaluator,
// WebGL2 R32F/R32I atlas packer, and procedural hull SDF brick baker.
// Matches `crates/lam-artifacts/src/lib.rs` and `stdlib/sdf_brick.lam`.

/**
 * Normalizes Format-v2 SDFBrick metadata from either `lamx sdf bake` (`activeBlocks`)
 * or `validation/bricks/*.json` (`activeBlockCount`).
 */
export function normalizeBrickMeta(raw) {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Invalid SDFBrick metadata JSON');
  }
  const formatVersion = Number(raw.formatVersion ?? raw.format_version ?? 0);
  if (formatVersion !== 2) {
    throw new Error(`Unsupported SDFBrick formatVersion ${formatVersion} (expected 2)`);
  }
  const dims = raw.dims.map(Number);
  const origin = raw.origin.map(Number);
  const spacing = raw.spacing.map(Number);
  const blockSize = Number(raw.blockSize ?? raw.block_size ?? 8);
  const blockDims = (raw.blockDims ?? raw.block_dims ?? dims.map(d => Math.ceil(d / blockSize))).map(Number);
  const activeBlocks = Number(raw.activeBlocks ?? raw.activeBlockCount ?? raw.active_blocks ?? 0);
  const symAxis = Number(raw.symAxis ?? raw.sym_axis ?? -1);
  const symValue = Number(raw.symValue ?? raw.sym_value ?? 0.0);
  const band = Number(raw.band ?? 0.0);
  const coarseRaw = raw.coarse;
  if (!coarseRaw) {
    throw new Error('Missing `coarse` section in SDFBrick metadata');
  }
  const coarse = {
    dims: coarseRaw.dims.map(Number),
    origin: coarseRaw.origin.map(Number),
    spacing: coarseRaw.spacing.map(Number),
  };
  return {
    formatVersion,
    dims,
    origin,
    spacing,
    blockSize,
    blockDims,
    activeBlocks,
    symAxis,
    symValue,
    band,
    coarse,
    frame: raw.frame ?? null,
    reference: raw.reference ?? null,
    epsSdf: Number.isFinite(raw.epsSdf) ? Number(raw.epsSdf) : null,
  };
}

/**
 * Validates structural invariants matching `SdfBrickArtifact::validate`.
 */
export function validateBrick(brick) {
  const m = brick.meta;
  if (m.formatVersion !== 2) {
    throw new Error(`Unsupported formatVersion ${m.formatVersion} (expected 2)`);
  }
  if (m.blockSize < 1) {
    throw new Error('blockSize must be >= 1');
  }
  for (let k = 0; k < 3; k++) {
    if (m.dims[k] < 2) throw new Error(`fine dims[${k}] = ${m.dims[k]} must be >= 2`);
    if (!Number.isFinite(m.spacing[k]) || m.spacing[k] <= 0) {
      throw new Error(`fine spacing[${k}] = ${m.spacing[k]} must be finite and > 0`);
    }
    if (!Number.isFinite(m.origin[k])) throw new Error(`fine origin[${k}] must be finite`);
    const expectBd = Math.ceil(m.dims[k] / m.blockSize);
    if (m.blockDims[k] !== expectBd) {
      throw new Error(`blockDims[${k}] = ${m.blockDims[k]} != ceil(dims/blockSize) = ${expectBd}`);
    }
    if (m.coarse.dims[k] < 2) throw new Error(`coarse dims[${k}] = ${m.coarse.dims[k]} must be >= 2`);
    if (!Number.isFinite(m.coarse.spacing[k]) || m.coarse.spacing[k] <= 0) {
      throw new Error(`coarse spacing[${k}] = ${m.coarse.spacing[k]} must be finite and > 0`);
    }
    if (!Number.isFinite(m.coarse.origin[k])) throw new Error(`coarse origin[${k}] must be finite`);
  }
  const expectSlots = m.blockDims[0] * m.blockDims[1] * m.blockDims[2];
  if (brick.slots.length !== expectSlots) {
    throw new Error(`blocks.bin length ${brick.slots.length} != blockDims product ${expectSlots}`);
  }
  const e = m.blockSize + 2;
  const blockElems = e * e * e;
  const expectPool = m.activeBlocks * blockElems;
  if (brick.pool.length < expectPool) {
    throw new Error(`pool.bin length ${brick.pool.length} < activeBlocks * (blockSize+2)^3 (${expectPool})`);
  }
  const maxPoolSlots = Math.floor(brick.pool.length / blockElems);
  for (let i = 0; i < brick.slots.length; i++) {
    const sl = brick.slots[i];
    if (sl >= 0 && sl >= maxPoolSlots) {
      throw new Error(`slots[${i}] = ${sl} exceeds pool slot capacity ${maxPoolSlots}`);
    }
  }
  const expectCoarse = (m.coarse.dims[0] + 2) * (m.coarse.dims[1] + 2) * (m.coarse.dims[2] + 2);
  if (brick.coarse.length !== expectCoarse) {
    throw new Error(`coarse.bin length ${brick.coarse.length} != padded coarse product ${expectCoarse}`);
  }
  return brick;
}

/**
 * Resolves `<base>` from `<base>.json` or `<base>`.
 */
export function resolveBrickBase(pathOrUrl) {
  return pathOrUrl.endsWith('.json') ? pathOrUrl.slice(0, -5) : pathOrUrl;
}

/**
 * Fetches a binary URL as an ArrayBuffer, transparently gunzipping if the URL ends
 * with `.gz` and the payload begins with the gzip magic bytes (0x1f, 0x8b).
 */
export async function fetchArrayBufferMaybeGzip(url, label = 'binary') {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed loading ${label} (${res.status} ${res.statusText}): ${res.url}`);
  }
  const rawBuf = await res.arrayBuffer();
  const bytes = new Uint8Array(rawBuf);
  const cleanPath = url.split('?')[0].toLowerCase();
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b && cleanPath.endsWith('.gz')) {
    if (typeof DecompressionStream !== 'function') {
      throw new Error(`Browser lacks DecompressionStream('gzip') required to load ${url}`);
    }
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([rawBuf]).stream().pipeThrough(ds);
    return new Response(stream).arrayBuffer();
  }
  return rawBuf;
}

/**
 * Fetches a Format-v2 two-level SDFBrick over HTTP from `<base>.json` (+ `.blocks.bin`, `.pool.bin`, `.coarse.bin`,
 * or `.bin.gz` when `rawMeta.compression === 'gzip'` or `rawMeta.files` specifies `.gz` paths).
 */
export async function loadBrickFromUrl(jsonUrl, name = null) {
  const base = resolveBrickBase(jsonUrl);
  const metaUrl = `${base}.json`;
  const metaRes = await fetch(metaUrl);
  if (!metaRes.ok) {
    throw new Error(`Failed loading SDF brick metadata (${metaRes.status} ${metaRes.statusText}): ${metaRes.url}`);
  }
  const rawMeta = await metaRes.json();
  const dir = metaUrl.includes('/') ? metaUrl.slice(0, metaUrl.lastIndexOf('/') + 1) : '';
  const suffix = rawMeta.compression === 'gzip' ? '.gz' : '';
  const resolveSidecar = (explicit, fallbackSuffix) => {
    if (explicit) {
      return /^https?:\/\//i.test(explicit) || explicit.startsWith('/') ? explicit : dir + explicit;
    }
    return `${base}${fallbackSuffix}${suffix}`;
  };
  const blocksUrl = resolveSidecar(rawMeta.files?.blocks, '.blocks.bin');
  const poolUrl = resolveSidecar(rawMeta.files?.pool, '.pool.bin');
  const coarseUrl = resolveSidecar(rawMeta.files?.coarse, '.coarse.bin');

  const [blocksBuf, poolBuf, coarseBuf] = await Promise.all([
    fetchArrayBufferMaybeGzip(blocksUrl, 'SDF brick blocks.bin'),
    fetchArrayBufferMaybeGzip(poolUrl, 'SDF brick pool.bin'),
    fetchArrayBufferMaybeGzip(coarseUrl, 'SDF brick coarse.bin'),
  ]);
  const meta = normalizeBrickMeta(rawMeta);
  const slots = new Int32Array(blocksBuf);
  const pool = new Float32Array(poolBuf);
  const coarse = new Float32Array(coarseBuf);
  const derivedName = name ?? meta.reference?.name ?? base.split('/').pop() ?? 'brick';
  return validateBrick({ name: derivedName, meta, slots, pool, coarse });
}

/**
 * Loads a Format-v2 two-level SDFBrick from a Map<filename, File|Blob> (drag-and-drop / file picker).
 */
export async function loadBrickFromFileMap(fileMap, jsonFileName) {
  const base = resolveBrickBase(jsonFileName);
  const getFile = (suffix) => {
    const exact = `${base}${suffix}`;
    if (fileMap.has(exact)) return fileMap.get(exact);
    // Match by basename if nested in dropped folder
    const wantTail = exact.split('/').pop();
    for (const [k, v] of fileMap.entries()) {
      if (k.split('/').pop() === wantTail) return v;
    }
    return null;
  };
  const fJson = getFile('.json');
  const fBlocks = getFile('.blocks.bin');
  const fPool = getFile('.pool.bin');
  const fCoarse = getFile('.coarse.bin');
  if (!fJson || !fBlocks || !fPool || !fCoarse) {
    const missing = [
      !fJson && `${base}.json`,
      !fBlocks && `${base}.blocks.bin`,
      !fPool && `${base}.pool.bin`,
      !fCoarse && `${base}.coarse.bin`,
    ].filter(Boolean);
    throw new Error(`Incomplete SDFBrick files; missing: ${missing.join(', ')}`);
  }
  const [rawText, blocksBuf, poolBuf, coarseBuf] = await Promise.all([
    fJson.text(),
    fBlocks.arrayBuffer(),
    fPool.arrayBuffer(),
    fCoarse.arrayBuffer(),
  ]);
  const meta = normalizeBrickMeta(JSON.parse(rawText));
  const slots = new Int32Array(blocksBuf);
  const pool = new Float32Array(poolBuf);
  const coarse = new Float32Array(coarseBuf);
  const name = meta.reference?.name ?? base.split('/').pop() ?? 'brick';
  return validateBrick({ name, meta, slots, pool, coarse });
}

/**
 * Computes local (rest-pose) AABB of a two-level SDFBrick including symmetry mirror and catamaran offset.
 */
export function computeLocalBrickBounds(meta, demihullOffset = 0.0) {
  const localMin = [meta.origin[0], meta.origin[1], meta.origin[2]];
  const localMax = [
    meta.origin[0] + Math.max(0, meta.dims[0] - 1) * meta.spacing[0],
    meta.origin[1] + Math.max(0, meta.dims[1] - 1) * meta.spacing[1],
    meta.origin[2] + Math.max(0, meta.dims[2] - 1) * meta.spacing[2],
  ];
  if (meta.symAxis >= 0 && meta.symAxis <= 2) {
    const ax = meta.symAxis;
    const half = Math.abs(localMax[ax] - meta.symValue);
    localMin[ax] = meta.symValue - half;
    localMax[ax] = meta.symValue + half;
  }
  if (Math.abs(demihullOffset) > 1e-9) {
    const off = Math.abs(demihullOffset);
    localMin[1] -= off;
    localMax[1] += off;
  }
  return { localMin, localMax };
}

/**
 * Rotates a 3D vector by unit quaternion q = [qw, qx, qy, qz] (body -> world).
 * Exact match to `quat_rotate_vec` in `crates/lam-render/src/raymarch.rs`.
 */
export function quatRotateVec(q, v) {
  const [w, x, y, z] = q;
  const tx = 2.0 * (y * v[2] - z * v[1]);
  const ty = 2.0 * (z * v[0] - x * v[2]);
  const tz = 2.0 * (x * v[1] - y * v[0]);
  return [
    v[0] + w * tx + (y * tz - z * ty),
    v[1] + w * ty + (z * tx - x * tz),
    v[2] + w * tz + (x * ty - y * tx),
  ];
}

/**
 * Returns column-major Float32Array(9) for R(q)^T (world -> body) matching `Quat2x2.toRotTranspose`
 * in `stdlib/vec.lam`, and column-major Float32Array(9) for R(q) (body -> world).
 */
export function quatToRotMatricesGL(qIn) {
  const n = Math.hypot(qIn[0], qIn[1], qIn[2], qIn[3]);
  const qw = n > 1e-12 ? qIn[0] / n : 1.0;
  const qx = n > 1e-12 ? qIn[1] / n : 0.0;
  const qy = n > 1e-12 ? qIn[2] / n : 0.0;
  const qz = n > 1e-12 ? qIn[3] / n : 0.0;

  const xx = qx * qx;
  const yy = qy * qy;
  const zz = qz * qz;
  const xy = qx * qy;
  const xz = qx * qz;
  const yz = qy * qz;
  const wx = qw * qx;
  const wy = qw * qy;
  const wz = qw * qz;

  // Row-major entries of R^T from stdlib/vec.lam:
  const rt00 = 1.0 - 2.0 * (yy + zz), rt01 = 2.0 * (xy + wz),       rt02 = 2.0 * (xz - wy);
  const rt10 = 2.0 * (xy - wz),       rt11 = 1.0 - 2.0 * (xx + zz), rt12 = 2.0 * (yz + wx);
  const rt20 = 2.0 * (xz + wy),       rt21 = 2.0 * (yz - wx),       rt22 = 1.0 - 2.0 * (xx + yy);

  // GLSL mat3 is column-major: [col0, col1, col2]
  const rotT = new Float32Array([
    rt00, rt10, rt20,
    rt01, rt11, rt21,
    rt02, rt12, rt22,
  ]);
  // R = (R^T)^T: columns of R are rows of R^T
  const rot = new Float32Array([
    rt00, rt01, rt02,
    rt10, rt11, rt12,
    rt20, rt21, rt22,
  ]);
  return { rotT, rot, q: [qw, qx, qy, qz] };
}

/**
 * Computes conservative world-space AABB for a posed brick by transforming all 8 local corners
 * via `cg + R(q) * (corner - pivot)`. Matches `raymarch.rs`.
 */
export function computeWorldBrickBounds(localMin, localMax, cg, pivot, quat) {
  const bmin = [Infinity, Infinity, Infinity];
  const bmax = [-Infinity, -Infinity, -Infinity];
  for (let sx = 0; sx < 2; sx++) {
    const cx = sx === 0 ? localMin[0] : localMax[0];
    for (let sy = 0; sy < 2; sy++) {
      const cy = sy === 0 ? localMin[1] : localMax[1];
      for (let sz = 0; sz < 2; sz++) {
        const cz = sz === 0 ? localMin[2] : localMax[2];
        const rel = [cx - pivot[0], cy - pivot[1], cz - pivot[2]];
        const rot = quatRotateVec(quat, rel);
        for (let ax = 0; ax < 3; ax++) {
          const w = cg[ax] + rot[ax];
          if (w < bmin[ax]) bmin[ax] = w;
          if (w > bmax[ax]) bmax[ax] = w;
        }
      }
    }
  }
  return { bmin, bmax };
}

/**
 * Packs a flat 1D TypedArray into a 2D power-of-two width atlas layout `{ width, height, shift, mask, data }`
 * suitable for WebGL2 `R32F` / `R32I` `texelFetch(tex, ivec2(idx & mask, idx >> shift), 0).r`.
 */
export function packLinearToAtlas2D(typedArray, maxTexSize = 4096) {
  const len = Math.max(1, typedArray.length);
  const maxW = Math.min(4096, Math.max(64, maxTexSize));
  // Pick smallest power-of-two width <= maxW that keeps height <= maxTexSize
  let shift = 6;
  while ((1 << (shift + 1)) <= maxW && Math.ceil(len / (1 << shift)) > maxTexSize) {
    shift++;
  }
  // Prefer reasonably wide rows (up to min(2048, maxW)) for cache locality without exceeding maxW
  const targetW = Math.min(2048, maxW);
  while ((1 << (shift + 1)) <= targetW && (1 << shift) < len) {
    shift++;
  }
  const width = 1 << shift;
  const mask = width - 1;
  const height = Math.ceil(len / width);
  if (height > maxTexSize) {
    throw new Error(`Buffer length ${len} exceeds WebGL2 max 2D texture capacity (${width}x${maxTexSize})`);
  }
  const Ctor = typedArray.constructor;
  const padded = new Ctor(width * height);
  if (typedArray.length > 0) {
    padded.set(typedArray, 0);
  }
  return { width, height, shift, mask, data: padded };
}

/**
 * Exact CPU/JS reference two-level quadratic B-spline SDF evaluation matching
 * `SdfBrickArtifact::sample_phi` and `stdlib/sdf_brick.lam`.
 */
export function sampleBrickPhi(brick, worldPos, demihullOffset = 0.0) {
  const m = brick.meta;
  const pos = [worldPos[0], worldPos[1], worldPos[2]];

  if (m.symAxis >= 0 && m.symAxis <= 2) {
    const ax = m.symAxis;
    const dOuter = pos[ax] - m.symValue;
    const c1 = dOuter < 0.0 ? m.symValue - dOuter : pos[ax];
    const c2 = c1 - demihullOffset;
    const delta = c2 - m.symValue;
    pos[ax] = delta < 0.0 ? m.symValue - delta : c2;
  }

  const quadBasis = (u, nAxis) => {
    const uc = Math.max(0.0, Math.min(nAxis - 1, u));
    const iNode = Math.max(0, Math.min(nAxis - 1, Math.floor(uc + 0.5)));
    const s = uc - iNode;
    const a = 0.5 - s;
    const b = 0.5 + s;
    return [iNode + 1, [0.5 * a * a, 0.75 - s * s, 0.5 * b * b]];
  };

  const boxExtDist = (p, origin, spacing, dims) => {
    let e2 = 0.0;
    for (let k = 0; k < 3; k++) {
      const lo = origin[k];
      const hi = lo + (dims[k] - 1) * spacing[k];
      const e = p[k] < lo ? p[k] - lo : p[k] > hi ? p[k] - hi : 0.0;
      e2 += e * e;
    }
    return Math.sqrt(e2);
  };

  const [nx, ny, nz] = m.dims;
  const [ox, oy, oz] = m.origin;
  const [hx, hy, hz] = m.spacing;
  const b = m.blockSize;
  const [, bdy, bdz] = m.blockDims;

  const ux = (pos[0] - ox) / hx;
  const uy = (pos[1] - oy) / hy;
  const uz = (pos[2] - oz) / hz;
  const exTol = (nx - 1) * 1e-6 + 1e-6;
  const eyTol = (ny - 1) * 1e-6 + 1e-6;
  const ezTol = (nz - 1) * 1e-6 + 1e-6;
  const inFine =
    ux >= -exTol && ux <= nx - 1 + exTol &&
    uy >= -eyTol && uy <= ny - 1 + eyTol &&
    uz >= -ezTol && uz <= nz - 1 + ezTol;

  if (b > 0 && inFine && brick.slots.length > 0 && brick.pool.length > 0) {
    const [ix, wx] = quadBasis(ux, nx);
    const [iy, wy] = quadBasis(uy, ny);
    const [iz, wz] = quadBasis(uz, nz);
    const blx = Math.floor((ix - 1) / b);
    const bly = Math.floor((iy - 1) / b);
    const blz = Math.floor((iz - 1) / b);
    const slot = brick.slots[(blx * bdy + bly) * bdz + blz];
    if (slot >= 0) {
      const e = b + 2;
      const e2 = e * e;
      const lx = (ix - 1) - blx * b;
      const ly = (iy - 1) - bly * b;
      const lz = (iz - 1) - blz * b;
      const base = slot * e * e2 + (lx * e + ly) * e + lz;
      let phiIn = 0.0;
      for (let da = 0; da < 3; da++) {
        for (let db = 0; db < 3; db++) {
          const off = base + da * e2 + db * e;
          const fz =
            wz[0] * brick.pool[off] +
            wz[1] * brick.pool[off + 1] +
            wz[2] * brick.pool[off + 2];
          phiIn += wx[da] * wy[db] * fz;
        }
      }
      return phiIn + boxExtDist(pos, m.origin, m.spacing, m.dims);
    }
  }

  const [cnx, cny, cnz] = m.coarse.dims;
  const [cox, coy, coz] = m.coarse.origin;
  const [chx, chy, chz] = m.coarse.spacing;
  const [ix, wx] = quadBasis((pos[0] - cox) / chx, cnx);
  const [iy, wy] = quadBasis((pos[1] - coy) / chy, cny);
  const [iz, wz] = quadBasis((pos[2] - coz) / chz, cnz);
  const cpy = cny + 2;
  const cpz = cnz + 2;
  const sx = cpy * cpz;
  const base = (ix - 1) * sx + (iy - 1) * cpz + (iz - 1);
  let phiIn = 0.0;
  for (let da = 0; da < 3; da++) {
    for (let db = 0; db < 3; db++) {
      const off = base + da * sx + db * cpz;
      const fz =
        wz[0] * brick.coarse[off] +
        wz[1] * brick.coarse[off + 1] +
        wz[2] * brick.coarse[off + 2];
      phiIn += wx[da] * wy[db] * fz;
    }
  }
  return phiIn + boxExtDist(pos, m.coarse.origin, m.coarse.spacing, m.coarse.dims);
}

// ============================================================================
// Procedural Format-v2 Two-Level SDF Brick Baker (for zero-setup browser demo)
// ============================================================================

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Smooth polynomial max (C1) for clean bevelled deck/transom edges so eikonal |grad phi| stays ~1.
 */
function smax(a, b, k) {
  const h = Math.max(k - Math.abs(a - b), 0.0) / k;
  return Math.max(a, b) + h * h * k * 0.25;
}

/**
 * Evaluates a smooth, near-eikonal SDF for an analytic parabolic Wigley hull:
 *   x in [-L/2, +L/2] (bow at -L/2, stern at +L/2), y >= 0 (symmetric), keel z = -T, deck z = +F.
 */
function analyticWigleySdf(x, y, z, L, B, T, F) {
  const halfL = 0.5 * L;
  const halfB = 0.5 * B;
  const ay = Math.abs(y);

  // Longitudinal envelope fx(x) = 1 - (x/halfL)^2 clamped smoothly at bow/stern
  const xi = clamp(x / halfL, -1.0, 1.0);
  const fx = Math.max(0.0, 1.0 - xi * xi);
  const dfxDx = (-2.0 * xi) / halfL;

  // Vertical profile fz(z) = 1 - (-z/T)^2 below WL, wall-sided with slight sheer flare above WL
  let fz, dfzDz;
  if (z < 0.0) {
    const s = clamp(-z / T, 0.0, 1.0);
    fz = Math.max(0.0, 1.0 - s * s);
    dfzDz = (2.0 * s) / T;
  } else {
    fz = 1.0;
    dfzDz = 0.0;
  }

  const ySurf = halfB * fx * fz;
  // Implicit side surface g(x, y, z) = |y| - ySurf(x, z), normalized by |grad g|
  const gx = -halfB * dfxDx * fz;
  const gz = -halfB * fx * dfzDz;
  const gNorm = Math.hypot(gx, 1.0, gz);
  const dSide = (ay - ySurf) / gNorm;

  // Deck plane with gentle sheer rise toward bow (-x) and stern (+x)
  const sheer = F + 0.035 * L * (xi * xi * (x < 0 ? 1.1 : 0.45));
  const dDeck = z - sheer;
  const dKeel = -T - z;
  const dEnds = Math.abs(x) - halfL;

  // Combine watertight hull volume with subtle fillet at sheer/keel
  let d = smax(dSide, dDeck, 0.015 * B);
  d = smax(d, dKeel, 0.015 * B);
  d = smax(d, dEnds, 0.012 * B);
  return d;
}

/**
 * Evaluates a hard-chine warped planing monohull (Fridsma-inspired V-hull with transom & flared bow).
 * Bow at -L/2, flat transom at +L/2.
 */
function analyticPlaningSdf(x, y, z, L, B, T, F) {
  const halfL = 0.5 * L;
  const halfB = 0.5 * B;
  const ay = Math.abs(y);

  // u = 0 at bow (-L/2), u = 1 at transom (+L/2)
  const u = clamp((x + halfL) / L, 0.0, 1.0);
  // Bow tapers smoothly over forward 45%, parallel beam aft
  const bowT = clamp(u / 0.45, 0.0, 1.0);
  const beamEnv = bowT * bowT * (3.0 - 2.0 * bowT);
  const halfBeam = halfB * (0.04 + 0.96 * beamEnv);

  // Keel rocker rises sharply at the bow stem
  const stemRise = Math.pow(Math.max(0.0, 1.0 - u / 0.28), 2.2) * (T + 0.75 * F);
  const zKeel = -T + stemRise;

  // Deadrise angle (20 deg aft -> 42 deg at bow)
  const deadriseRad = (20.0 + 22.0 * Math.pow(1.0 - u, 1.8)) * (Math.PI / 180.0);
  const tanBeta = Math.tan(deadriseRad);

  // Bottom V-plane: z >= zKeel + ay * tan(beta)
  const cosB = Math.cos(deadriseRad);
  const sinB = Math.sin(deadriseRad);
  const dBottom = (zKeel + ay * tanBeta - z) * cosB;

  // Chine height & topside flare (10 deg aft -> 22 deg bow)
  const zChine = zKeel + halfBeam * tanBeta;
  const flare = 0.12 + 0.24 * (1.0 - u);
  const yTopside = halfBeam + Math.max(0.0, z - zChine) * flare;
  const dTopside = (ay - yTopside) / Math.hypot(1.0, flare);

  // Sheer deck (higher at bow)
  const zDeck = F + 0.055 * L * Math.pow(1.0 - u, 1.7);
  const dDeck = z - zDeck;

  // Transom (+L/2) & bow stem (-L/2)
  const dTransom = x - halfL;
  const dBow = -halfL - x;

  let d = smax(dBottom, dTopside, 0.018 * B);
  d = smax(d, dDeck, 0.02 * B);
  d = smax(d, dTransom, 0.015 * B);
  d = smax(d, dBow, 0.02 * B);
  return d;
}

/**
 * Bakes a genuine Format-v2 two-level sparse-fine + coarse SDF brick in pure JS
 * from any analytic signed-distance function `sdfFn(x, y, z)`.
 */
export function bakeTwoLevelBrickFromFn({
  name,
  sdfFn,
  halfBoxMin,
  halfBoxMax,
  hFine,
  blockSize = 8,
  symAxis = 1,
  symValue = 0.0,
  bandCells = 3.5,
  reference = null,
}) {
  const padFine = 3 * hFine;
  const origin = [
    halfBoxMin[0] - padFine,
    symAxis === 1 ? symValue : halfBoxMin[1] - padFine,
    halfBoxMin[2] - padFine,
  ];
  const maxPt = [
    halfBoxMax[0] + padFine,
    halfBoxMax[1] + padFine,
    halfBoxMax[2] + padFine,
  ];
  const dims = [
    Math.max(4, Math.ceil((maxPt[0] - origin[0]) / hFine) + 1),
    Math.max(4, Math.ceil((maxPt[1] - origin[1]) / hFine) + 1),
    Math.max(4, Math.ceil((maxPt[2] - origin[2]) / hFine) + 1),
  ];
  const spacing = [hFine, hFine, hFine];
  const band = bandCells * hFine;

  // Coarse grid at 2x fine spacing with extra padding
  const hCoarse = 2.0 * hFine;
  const cPad = 2 * hCoarse;
  const cOrigin = [
    origin[0] - cPad,
    symAxis === 1 ? symValue : origin[1] - cPad,
    origin[2] - cPad,
  ];
  const cDims = [
    Math.max(4, Math.ceil((maxPt[0] + cPad - cOrigin[0]) / hCoarse) + 1),
    Math.max(4, Math.ceil((maxPt[1] + cPad - cOrigin[1]) / hCoarse) + 1),
    Math.max(4, Math.ceil((maxPt[2] + cPad - cOrigin[2]) / hCoarse) + 1),
  ];
  const cSpacing = [hCoarse, hCoarse, hCoarse];

  const cpx = cDims[0] + 2;
  const cpy = cDims[1] + 2;
  const cpz = cDims[2] + 2;
  const coarse = new Float32Array(cpx * cpy * cpz);
  for (let ix = 0; ix < cpx; ix++) {
    const x = cOrigin[0] + (ix - 1) * hCoarse;
    for (let iy = 0; iy < cpy; iy++) {
      const y = cOrigin[1] + (iy - 1) * hCoarse;
      const rowBase = (ix * cpy + iy) * cpz;
      for (let iz = 0; iz < cpz; iz++) {
        const z = cOrigin[2] + (iz - 1) * hCoarse;
        coarse[rowBase + iz] = sdfFn(x, y, z);
      }
    }
  }

  // Sparse fine blocks around |phi| <= band + blockHalfDiag
  const blockDims = dims.map(d => Math.ceil(d / blockSize));
  const [bdx, bdy, bdz] = blockDims;
  const slots = new Int32Array(bdx * bdy * bdz);
  slots.fill(-1);
  const edge = blockSize + 2;
  const blkStride = edge * edge * edge;
  const halfBlockDiag = 0.5 * Math.sqrt(3) * blockSize * hFine;
  const activeCoords = [];

  for (let bx = 0; bx < bdx; bx++) {
    const cx = origin[0] + (bx * blockSize + 0.5 * (blockSize - 1)) * hFine;
    for (let by = 0; by < bdy; by++) {
      const cy = origin[1] + (by * blockSize + 0.5 * (blockSize - 1)) * hFine;
      for (let bz = 0; bz < bdz; bz++) {
        const cz = origin[2] + (bz * blockSize + 0.5 * (blockSize - 1)) * hFine;
        const dCtr = sdfFn(cx, cy, cz);
        if (Math.abs(dCtr) <= band + halfBlockDiag + hFine) {
          const slotIdx = activeCoords.length;
          slots[(bx * bdy + by) * bdz + bz] = slotIdx;
          activeCoords.push([bx, by, bz]);
        }
      }
    }
  }

  const pool = new Float32Array(Math.max(1, activeCoords.length) * blkStride);
  for (let s = 0; s < activeCoords.length; s++) {
    const [bx, by, bz] = activeCoords[s];
    const baseIx = bx * blockSize - 1;
    const baseIy = by * blockSize - 1;
    const baseIz = bz * blockSize - 1;
    const slotBase = s * blkStride;
    for (let lx = 0; lx < edge; lx++) {
      const x = origin[0] + (baseIx + lx) * hFine;
      for (let ly = 0; ly < edge; ly++) {
        const y = origin[1] + (baseIy + ly) * hFine;
        const off = slotBase + (lx * edge + ly) * edge;
        for (let lz = 0; lz < edge; lz++) {
          const z = origin[2] + (baseIz + lz) * hFine;
          pool[off + lz] = sdfFn(x, y, z);
        }
      }
    }
  }

  const meta = {
    formatVersion: 2,
    dims,
    origin,
    spacing,
    blockSize,
    blockDims,
    activeBlocks: activeCoords.length,
    symAxis,
    symValue,
    band,
    coarse: { dims: cDims, origin: cOrigin, spacing: cSpacing },
    frame: { forward: '-x', starboard: '+y', up: '+z', units: 'm' },
    reference,
    epsSdf: 1.7 * hFine,
  };

  return validateBrick({ name, meta, slots, pool, coarse });
}

/**
 * Built-in procedural demo hull bricks (fast, <40ms bake, genuine Format-v2 two-level SDF).
 */
export function createDemoHullBrick(preset = 'wigley') {
  if (preset === 'planing') {
    const L = 3.2, B = 0.72, T = 0.17, F = 0.28;
    return bakeTwoLevelBrickFromFn({
      name: 'demo_planing_monohull',
      sdfFn: (x, y, z) => analyticPlaningSdf(x, y, z, L, B, T, F),
      halfBoxMin: [-0.5 * L, 0.0, -T],
      halfBoxMax: [0.5 * L, 0.5 * B + 0.08, F + 0.06 * L],
      hFine: 0.025,
      blockSize: 8,
      symAxis: 1,
      symValue: 0.0,
      reference: { name: 'Demo Planing Monohull (Hard-Chine V-Hull)', L_m: L, B_m: B, T_m: T },
    });
  }
  if (preset === 'catamaran') {
    const L = 3.0, B = 0.24, T = 0.18, F = 0.20;
    return bakeTwoLevelBrickFromFn({
      name: 'demo_wigley_catamaran',
      sdfFn: (x, y, z) => analyticWigleySdf(x, y, z, L, B, T, F),
      halfBoxMin: [-0.5 * L, 0.0, -T],
      halfBoxMax: [0.5 * L, 0.5 * B, F + 0.04 * L],
      hFine: 0.020,
      blockSize: 8,
      symAxis: 1,
      symValue: 0.0,
      reference: { name: 'Demo Wigley Catamaran (Demihull Fold)', L_m: L, B_m: B, T_m: T, demihullOffset: 0.55 },
    });
  }
  // Default: Kajitani-style Wigley parabolic hull
  const L = 3.0, B = 0.36, T = 0.20, F = 0.20;
  return bakeTwoLevelBrickFromFn({
    name: 'demo_wigley_hull',
    sdfFn: (x, y, z) => analyticWigleySdf(x, y, z, L, B, T, F),
    halfBoxMin: [-0.5 * L, 0.0, -T],
    halfBoxMax: [0.5 * L, 0.5 * B, F + 0.04 * L],
    hFine: 0.022,
    blockSize: 8,
    symAxis: 1,
    symValue: 0.0,
    reference: { name: 'Demo Wigley Parabolic Hull', L_m: L, B_m: B, T_m: T },
  });
}
