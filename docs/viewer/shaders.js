// WebGL2 (GLSL ES 3.00) port of `lam_sdf_brick/sdf_raymarch.{lam,lay}` (`render_two_level_sdf`)
// and `stdlib/sdf_brick.lam` (C1 quadratic B-spline two-level SDF evaluation + SE(3) 6DOF pose +
// symmetry/catamaran fold + dynamic time-stepped free-surface heightfield eta(x, y)).

export const VERTEX_SHADER_SRC = `#version 300 es
precision highp float;

void main() {
  // Fullscreen triangle covering NDC [-1, 1]^2 with zero VBOs
  vec2 pos = vec2(
    float((gl_VertexID & 1) << 2) - 1.0,
    float((gl_VertexID & 2) << 1) - 1.0
  );
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

export const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp isampler2D;

out vec4 fragColor;

// --- Two-Level SDF Brick Buffers (packed as 2D power-of-two R32F / R32I textures) ---
uniform sampler2D  uPoolTex;
uniform isampler2D uSlotsTex;
uniform sampler2D  uCoarseTex;
uniform sampler2D  uDPoolTex;
uniform sampler2D  uDCoarseTex;

uniform int uPoolMask;
uniform int uPoolShift;
uniform int uPoolLen;
uniform int uSlotsMask;
uniform int uSlotsShift;
uniform int uSlotsLen;
uniform int uCoarseMask;
uniform int uCoarseShift;
uniform int uCoarseLen;

uniform int uHasAdjPool;
uniform int uHasAdjCoarse;

// --- Two-Level Brick Dimensions & Geometry ---
uniform ivec3 uFineDims;
uniform vec3  uFineOrigin;
uniform vec3  uFineSpacing;
uniform vec3  uInvFineSpacing;
uniform int   uBlockSize;
uniform ivec3 uBlockDims;

uniform ivec3 uCoarseDims;
uniform vec3  uCoarseOrigin;
uniform vec3  uCoarseSpacing;
uniform vec3  uInvCoarseSpacing;

uniform int   uSymAxis;
uniform float uSymValue;
uniform float uFineBandGuard;

// --- 6DOF Rigid-Body Pose ---
uniform vec3  uCg;
uniform vec3  uPivot;
uniform mat3  uRotT;          // R(q)^T : world -> body
uniform mat3  uRot;           // R(q)   : body  -> world
uniform float uDemihullOffset;

// --- Time-Stepped 2D Free-Surface Wave Heightfield eta(x, y) ---
// Stored as R32F 2D texture of size (width = ny, height = nx), texel (iy, ix) = eta[ix * ny + iy].
// Two textures A & B allow smooth 60fps temporal interpolation between simulation trace frames.
uniform sampler2D uWaveTexA;
uniform sampler2D uWaveTexB;
uniform float uWaveBlend;     // in [0, 1]
uniform int   uWaveActive;
uniform ivec2 uWaveDims;      // (nx, ny)
uniform vec2  uWaveOrigin;    // (originX, originY)
uniform vec2  uWaveSpacing;   // (dx, dy)
uniform float uWaveMaxAmp;
uniform float uWaveAmpScale;
uniform int   uWaveSymY;

// --- Camera & Render Configuration ---
uniform vec2  uResolution;
uniform int   uMode;          // 0=shaded, 1=cutcell, 2=cutaway, 3=zebra, 4=diag, 5=adjoint
uniform vec3  uEye;
uniform vec3  uCamFwd;
uniform vec3  uCamRight;
uniform vec3  uCamUp;
uniform vec3  uUpHint;
uniform float uTanHalfFov;
uniform vec3  uBoxMin;
uniform vec3  uBoxMax;
uniform float uDx;
uniform float uEpsSdf;
uniform vec3  uSliceNormal;
uniform float uSliceOffset;
uniform float uSceneScale;
uniform int   uShowWater;
uniform int   uShowLines;
uniform float uLineSpacing;
uniform int   uShowFloor;
uniform float uFloorZ;
uniform float uAdjScale;
uniform int   uSsaa;          // 1 or 2

// --- Optional 3D Volumetric Propwash (upstream inflow + helical tip vortices + hub vortex + rudder deflection) ---
uniform vec3  uPropOrigin;    // hub center in world coords [x, y, z]
uniform vec4  uPropParams;    // (radius, pitch, C_T, wakeLen); radius <= 0 disables
uniform vec4  uPropSpin;      // (blades, spinAngleRad, tipPhaseRad, simTime)
uniform vec4  uRudderParams;  // (xPivot, chord, helmRad, enabled)
uniform vec4  uRudderZ;       // (zMin, zMax, stockZTop, yPivot)

// --- Optional 3D CFD Scalar Wake Volume (R8 packed 2D atlas: width = ny * nz, height = nx) ---
uniform sampler2D uVolTexA;
uniform sampler2D uVolTexB;
uniform float uVolBlend;
uniform int   uVolActive;
uniform ivec3 uVolDims;       // (nx, ny, nz)
uniform vec3  uVolOrigin;     // world origin
uniform vec3  uVolSpacing;    // (dx, dy, dz)
uniform vec4  uVolParams;     // (densityScale, threshold, style, unused)

// --- Optional 3D Hydrofoil Tip-Vortex Ribbons (RGBA32F: width = segCount, height = 4) ---
uniform sampler2D uRibbonTex;
uniform vec4  uRibbonParams;  // (ribbonCount, segCount, baseCoreRadius, intensity)
uniform vec3  uRibbonBoxMin;
uniform vec3  uRibbonBoxMax;

// --- Optional Animated Surface Wake Foam & Subsurface Transom/Strut Bubble Plume ---
uniform vec4  uWakeParams;    // (speedMps, foamStrength, hullHalfLen, plumeDepth)
uniform vec4  uWakeExtra;     // (simTime, sternX, wakeHalfWidth, strutCount)
uniform vec2  uStrutX;        // body-frame x of up to 2 surface-piercing struts

// --- Optional Distant Shoreline & Floating Channel Buoys (motion reference) ---
uniform vec4  uEnvParams;     // (enabled, speedMps, simTime, buoyLaneY)
uniform vec4  uEnvStyle;      // (buoySpacing, buoyRadius, shoreDist, shoreHeight)
uniform vec4  uEnvPose;       // (cos(courseYaw), sin(courseYaw), shipX_earth, shipY_earth)

const float PI = 3.14159265358979323846;
const float TWO_PI = 6.28318530717958647692;

// ============================================================================
// Low-Level Packed Buffer Fetches (exact 1-to-1 with Metal flat buffers)
// ============================================================================

float fetchPool(int idx) {
  return texelFetch(uPoolTex, ivec2(idx & uPoolMask, idx >> uPoolShift), 0).r;
}

int fetchSlot(int idx) {
  return texelFetch(uSlotsTex, ivec2(idx & uSlotsMask, idx >> uSlotsShift), 0).r;
}

float fetchCoarse(int idx) {
  return texelFetch(uCoarseTex, ivec2(idx & uCoarseMask, idx >> uCoarseShift), 0).r;
}

float fetchDPool(int idx) {
  return texelFetch(uDPoolTex, ivec2(idx & uPoolMask, idx >> uPoolShift), 0).r;
}

float fetchDCoarse(int idx) {
  return texelFetch(uDCoarseTex, ivec2(idx & uCoarseMask, idx >> uCoarseShift), 0).r;
}

float fetchWaveSample(int ix, int iy) {
  float a = texelFetch(uWaveTexA, ivec2(iy, ix), 0).r;
  if (uWaveBlend <= 1e-5) {
    return a;
  }
  float b = texelFetch(uWaveTexB, ivec2(iy, ix), 0).r;
  return mix(a, b, uWaveBlend);
}

// ============================================================================
// Math & Geometry Primitives (exact port of lam_sdf_brick/sdf_raymarch.lam)
// ============================================================================

vec3 v3Norm(vec3 v) {
  float l2 = dot(v, v);
  return (l2 > 1e-24) ? v * inversesqrt(l2) : vec3(0.0);
}

float smoothstep01(float x) {
  float t = clamp(x, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

float aaLine(float dist, float halfWidth, float pxSize) {
  float fw = max(pxSize, 1e-6);
  float effHalf = max(halfWidth, 0.55 * fw);
  float fade = clamp((2.0 * halfWidth) / fw, 0.0, 1.0);
  float cov = 1.0 - smoothstep01((abs(dist) - effHalf) / fw + 0.5);
  return cov * fade;
}

vec2 rayBoxHit(vec3 ro, vec3 rd, vec3 bMin, vec3 bMax) {
  vec3 safeRd = vec3(
    abs(rd.x) > 1e-6 ? rd.x : 1e-6,
    abs(rd.y) > 1e-6 ? rd.y : 1e-6,
    abs(rd.z) > 1e-6 ? rd.z : 1e-6
  );
  vec3 invD = 1.0 / safeRd;
  vec3 t0 = (bMin - ro) * invD;
  vec3 t1 = (bMax - ro) * invD;
  vec3 tSmall = min(t0, t1);
  vec3 tBig = max(t0, t1);
  float tMin = max(max(max(tSmall.x, tSmall.y), tSmall.z), 0.0);
  float tMax = min(min(tBig.x, tBig.y), tBig.z);
  return vec2(tMin, tMax);
}

vec2 rayZSlabHit(vec3 ro, vec3 rd, float zLo, float zHi) {
  if (abs(rd.z) > 1e-6) {
    float invZ = 1.0 / rd.z;
    float tz0 = (zLo - ro.z) * invZ;
    float tz1 = (zHi - ro.z) * invZ;
    return vec2(max(min(tz0, tz1), 0.0), max(tz0, tz1));
  } else if (ro.z >= zLo && ro.z <= zHi) {
    return vec2(0.0, 1e9);
  } else {
    return vec2(1e9, -1e9);
  }
}

vec2 clipRayHalfSpace(vec3 ro, vec3 rd, float tNear, float tFar, vec3 planeN, float planeOff) {
  float denom = dot(rd, planeN);
  float d0 = dot(ro, planeN) - planeOff;
  if (abs(denom) > 1e-6) {
    float tPlane = -d0 / denom;
    if (denom > 0.0) {
      return vec2(max(tNear, tPlane), tFar);
    } else {
      return vec2(tNear, min(tFar, tPlane));
    }
  } else if (d0 >= -1e-5) {
    return vec2(tNear, tFar);
  } else {
    return vec2(1e9, -1e9);
  }
}

float pixelWorldSize(float t, float tanHalfFov, float height) {
  return (2.0 * max(t, 1e-4) * tanHalfFov) / height;
}

float sdfSmoothstepChi(float phi, float epsSdf) {
  float sig = clamp(0.5 - phi / (2.0 * epsSdf), 0.0, 1.0);
  return sig * sig * (3.0 - 2.0 * sig);
}

// ============================================================================
// Two-Level C1 Quadratic B-Spline SDF Evaluator (exact port of stdlib/sdf_brick.lam)
// ============================================================================

vec3 sdfFoldBodyPointPhi(vec3 bPt) {
  if (uSymAxis == 1) {
    float dOuter = bPt.y - uSymValue;
    float c1 = (dOuter < 0.0) ? (uSymValue - dOuter) : bPt.y;
    float c2 = c1 - uDemihullOffset;
    float delta = c2 - uSymValue;
    return vec3(bPt.x, (delta < 0.0) ? (uSymValue - delta) : c2, bPt.z);
  } else if (uSymAxis == 0) {
    float dOuter = bPt.x - uSymValue;
    float c1 = (dOuter < 0.0) ? (uSymValue - dOuter) : bPt.x;
    float c2 = c1 - uDemihullOffset;
    float delta = c2 - uSymValue;
    return vec3((delta < 0.0) ? (uSymValue - delta) : c2, bPt.y, bPt.z);
  } else if (uSymAxis == 2) {
    float dOuter = bPt.z - uSymValue;
    float c1 = (dOuter < 0.0) ? (uSymValue - dOuter) : bPt.z;
    float c2 = c1 - uDemihullOffset;
    float delta = c2 - uSymValue;
    return vec3(bPt.x, bPt.y, (delta < 0.0) ? (uSymValue - delta) : c2);
  }
  return bPt;
}

vec3 sdfFoldBodyPointFull(vec3 bPt, out vec3 symFlips) {
  symFlips = vec3(1.0);
  if (uSymAxis == 1) {
    float dOuter = bPt.y - uSymValue;
    bool negOuter = dOuter < 0.0;
    float c1 = negOuter ? (uSymValue - dOuter) : bPt.y;
    float c2 = c1 - uDemihullOffset;
    float delta = c2 - uSymValue;
    bool negInner = delta < 0.0;
    float outY = negInner ? (uSymValue - delta) : c2;
    symFlips.y = (negOuter != negInner) ? -1.0 : 1.0;
    return vec3(bPt.x, outY, bPt.z);
  } else if (uSymAxis == 0) {
    float dOuter = bPt.x - uSymValue;
    bool negOuter = dOuter < 0.0;
    float c1 = negOuter ? (uSymValue - dOuter) : bPt.x;
    float c2 = c1 - uDemihullOffset;
    float delta = c2 - uSymValue;
    bool negInner = delta < 0.0;
    float outX = negInner ? (uSymValue - delta) : c2;
    symFlips.x = (negOuter != negInner) ? -1.0 : 1.0;
    return vec3(outX, bPt.y, bPt.z);
  } else if (uSymAxis == 2) {
    float dOuter = bPt.z - uSymValue;
    bool negOuter = dOuter < 0.0;
    float c1 = negOuter ? (uSymValue - dOuter) : bPt.z;
    float c2 = c1 - uDemihullOffset;
    float delta = c2 - uSymValue;
    bool negInner = delta < 0.0;
    float outZ = negInner ? (uSymValue - delta) : c2;
    symFlips.z = (negOuter != negInner) ? -1.0 : 1.0;
    return vec3(bPt.x, bPt.y, outZ);
  }
  return bPt;
}

void quadBasis1DPhi(float uCoord, int nAxis, out int iNode, out vec3 w) {
  int maxIdx = nAxis - 1;
  float uClamped = clamp(uCoord, 0.0, float(maxIdx));
  int iRaw = int(floor(uClamped + 0.5));
  iNode = min(iRaw, maxIdx);
  float s = uClamped - float(iNode);
  float a = 0.5 - s;
  float b = 0.5 + s;
  w = vec3(0.5 * a * a, 0.75 - s * s, 0.5 * b * b);
}

void quadBasis1D(float uCoord, int nAxis, out int iNode, out vec3 w, out vec3 dw) {
  int maxIdx = nAxis - 1;
  float uClamped = clamp(uCoord, 0.0, float(maxIdx));
  int iRaw = int(floor(uClamped + 0.5));
  iNode = min(iRaw, maxIdx);
  float s = uClamped - float(iNode);
  float a = 0.5 - s;
  float b = 0.5 + s;
  w = vec3(0.5 * a * a, 0.75 - s * s, 0.5 * b * b);
  dw = vec3(-a, -2.0 * s, b);
}

float sdfAabbDistFolded(ivec3 dims, vec3 origin, vec3 spacing, vec3 bPt) {
  vec3 maxBox = origin + vec3(dims - 1) * spacing;
  vec3 e = bPt - clamp(bPt, origin, maxBox);
  float ext2 = dot(e, e);
  return (ext2 > 0.0) ? sqrt(ext2) : 0.0;
}

float evalCoarsePhiFolded(vec3 bPt) {
  vec3 u = (bPt - uCoarseOrigin) * uInvCoarseSpacing;
  int ix, iy, iz;
  vec3 wx, wy, wz;
  quadBasis1DPhi(u.x, uCoarseDims.x, ix, wx);
  quadBasis1DPhi(u.y, uCoarseDims.y, iy, wy);
  quadBasis1DPhi(u.z, uCoarseDims.z, iz, wz);

  int cpy = uCoarseDims.y + 2;
  int cpz = uCoarseDims.z + 2;
  int csx = cpy * cpz;
  int c0 = ix * csx + iy * cpz + iz;

  float phiIn = 0.0;
  for (int da = 0; da < 3; da++) {
    int cx = c0 + da * csx;
    float sy = 0.0;
    for (int db = 0; db < 3; db++) {
      int cy = cx + db * cpz;
      float fz = wz.x * fetchCoarse(cy) + wz.y * fetchCoarse(cy + 1) + wz.z * fetchCoarse(cy + 2);
      sy += wy[db] * fz;
    }
    phiIn += wx[da] * sy;
  }
  return phiIn + sdfAabbDistFolded(uCoarseDims, uCoarseOrigin, uCoarseSpacing, bPt);
}

float evalCoarsePhiWorld(vec3 pWorld) {
  vec3 bRaw = uPivot + uRotT * (pWorld - uCg);
  vec3 bPt = sdfFoldBodyPointPhi(bRaw);
  return evalCoarsePhiFolded(bPt);
}

float evalTwoLevelPhi(vec3 pWorld, bool useCoarseOnly) {
  vec3 bRaw = uPivot + uRotT * (pWorld - uCg);
  vec3 bPt = sdfFoldBodyPointPhi(bRaw);

  if (!useCoarseOnly && uBlockSize > 0) {
    vec3 maxU = vec3(uFineDims - 1);
    vec3 epsU = maxU * 1e-6 + 1e-6;
    vec3 uFine = (bPt - uFineOrigin) * uInvFineSpacing;
    if (all(greaterThanEqual(uFine, -epsU)) && all(lessThanEqual(uFine, maxU + epsU))) {
      int nix, niy, niz;
      vec3 wx, wy, wz;
      quadBasis1DPhi(uFine.x, uFineDims.x, nix, wx);
      quadBasis1DPhi(uFine.y, uFineDims.y, niy, wy);
      quadBasis1DPhi(uFine.z, uFineDims.z, niz, wz);

      int bx = nix / uBlockSize;
      int by = niy / uBlockSize;
      int bz = niz / uBlockSize;
      int sIdx = (bx * uBlockDims.y + by) * uBlockDims.z + bz;
      int rawSlot = (sIdx >= 0 && sIdx < uSlotsLen) ? fetchSlot(sIdx) : -1;
      int edge = uBlockSize + 2;
      int edge2 = edge * edge;
      int blkStride = edge * edge2;
      int maxSlots = uPoolLen / blkStride;

      if (rawSlot >= 0 && rawSlot < maxSlots) {
        int lx = nix - bx * uBlockSize;
        int ly = niy - by * uBlockSize;
        int lz = niz - bz * uBlockSize;
        int b0 = rawSlot * blkStride + (lx * edge + ly) * edge + lz;
        float phiIn = 0.0;
        for (int da = 0; da < 3; da++) {
          int bxOff = b0 + da * edge2;
          float sy = 0.0;
          for (int db = 0; db < 3; db++) {
            int byOff = bxOff + db * edge;
            float fz = wz.x * fetchPool(byOff) + wz.y * fetchPool(byOff + 1) + wz.z * fetchPool(byOff + 2);
            sy += wy[db] * fz;
          }
          phiIn += wx[da] * sy;
        }
        return phiIn;
      }
    }
  }
  return evalCoarsePhiFolded(bPt);
}

// Analytical C1 (phi, gradWorld) + fine/coarse diagnostics + block boundary dist + optional @grad adjoint.
void evalTwoLevelPhiGrad(
  vec3 pWorld,
  out float outPhi,
  out vec3 outGradWorld,
  out bool outIsFine,
  out float outBlockDist,
  out float outAdjVal
) {
  vec3 dw = pWorld - uCg;
  vec3 bRaw = uPivot + uRotT * dw;
  vec3 symFlips;
  vec3 bPt = sdfFoldBodyPointFull(bRaw, symFlips);

  outIsFine = false;
  outBlockDist = -1.0;
  outAdjVal = 0.0;

  bool usedFine = false;
  if (uBlockSize > 0) {
    vec3 maxU = vec3(uFineDims - 1);
    vec3 epsU = maxU * 1e-6 + 1e-6;
    vec3 uFine = (bPt - uFineOrigin) * uInvFineSpacing;
    if (all(greaterThanEqual(uFine, -epsU)) && all(lessThanEqual(uFine, maxU + epsU))) {
      int nix, niy, niz;
      vec3 wx, wy, wz, dwxR, dwyR, dwzR;
      quadBasis1D(uFine.x, uFineDims.x, nix, wx, dwxR);
      quadBasis1D(uFine.y, uFineDims.y, niy, wy, dwyR);
      quadBasis1D(uFine.z, uFineDims.z, niz, wz, dwzR);

      int bx = nix / uBlockSize;
      int by = niy / uBlockSize;
      int bz = niz / uBlockSize;
      int sIdx = (bx * uBlockDims.y + by) * uBlockDims.z + bz;
      int rawSlot = (sIdx >= 0 && sIdx < uSlotsLen) ? fetchSlot(sIdx) : -1;
      int edge = uBlockSize + 2;
      int edge2 = edge * edge;
      int blkStride = edge * edge2;
      int maxSlots = uPoolLen / blkStride;

      if (rawSlot >= 0 && rawSlot < maxSlots) {
        usedFine = true;
        outIsFine = true;

        float bF = float(uBlockSize);
        vec3 fB = (uFine + 0.5) - vec3(bx, by, bz) * bF;
        vec3 dB = min(abs(fB), abs(bF - fB)) * uFineSpacing;
        outBlockDist = min(min(dB.x, dB.y), dB.z);

        vec3 dwx = dwxR * uInvFineSpacing.x;
        vec3 dwy = dwyR * uInvFineSpacing.y;
        vec3 dwz = dwzR * uInvFineSpacing.z;

        int lx = nix - bx * uBlockSize;
        int ly = niy - by * uBlockSize;
        int lz = niz - bz * uBlockSize;
        int b0 = rawSlot * blkStride + (lx * edge + ly) * edge + lz;

        float phiIn = 0.0;
        float gxIn = 0.0, gyIn = 0.0, gzIn = 0.0;
        for (int da = 0; da < 3; da++) {
          int bxOff = b0 + da * edge2;
          float sy = 0.0, dsy = 0.0, dsz = 0.0;
          for (int db = 0; db < 3; db++) {
            int byOff = bxOff + db * edge;
            float c0 = fetchPool(byOff);
            float c1 = fetchPool(byOff + 1);
            float c2 = fetchPool(byOff + 2);
            float zr = wz.x * c0 + wz.y * c1 + wz.z * c2;
            float zi = dwz.x * c0 + dwz.y * c1 + dwz.z * c2;
            sy += wy[db] * zr;
            dsy += dwy[db] * zr;
            dsz += wy[db] * zi;
          }
          phiIn += wx[da] * sy;
          gxIn += dwx[da] * sy;
          gyIn += wx[da] * dsy;
          gzIn += wx[da] * dsz;
        }

        vec3 maxBox = uFineOrigin + vec3(uFineDims - 1) * uFineSpacing;
        vec3 e = bPt - clamp(bPt, uFineOrigin, maxBox);
        float ext2 = dot(e, e);
        vec3 gFold = vec3(gxIn, gyIn, gzIn);
        if (ext2 > 0.0) {
          float invExt = inversesqrt(ext2);
          phiIn += ext2 * invExt;
          gFold = vec3(
            e.x != 0.0 ? e.x * invExt : gxIn,
            e.y != 0.0 ? e.y * invExt : gyIn,
            e.z != 0.0 ? e.z * invExt : gzIn
          );
        }
        outPhi = phiIn;
        outGradWorld = uRot * (gFold * symFlips);

        if (uHasAdjPool != 0) {
          float av = 0.0;
          for (int da = 0; da < 3; da++) {
            int bxOff = b0 + da * edge2;
            float sy = 0.0;
            for (int db = 0; db < 3; db++) {
              int byOff = bxOff + db * edge;
              float fz = wz.x * fetchDPool(byOff) + wz.y * fetchDPool(byOff + 1) + wz.z * fetchDPool(byOff + 2);
              sy += wy[db] * fz;
            }
            av += wx[da] * sy;
          }
          outAdjVal = av;
        }
      }
    }
  }

  if (!usedFine) {
    vec3 uC = (bPt - uCoarseOrigin) * uInvCoarseSpacing;
    int ix, iy, iz;
    vec3 wx, wy, wz, dwxR, dwyR, dwzR;
    quadBasis1D(uC.x, uCoarseDims.x, ix, wx, dwxR);
    quadBasis1D(uC.y, uCoarseDims.y, iy, wy, dwyR);
    quadBasis1D(uC.z, uCoarseDims.z, iz, wz, dwzR);

    vec3 dwx = dwxR * uInvCoarseSpacing.x;
    vec3 dwy = dwyR * uInvCoarseSpacing.y;
    vec3 dwz = dwzR * uInvCoarseSpacing.z;

    int cpy = uCoarseDims.y + 2;
    int cpz = uCoarseDims.z + 2;
    int csx = cpy * cpz;
    int c0 = ix * csx + iy * cpz + iz;

    float phiIn = 0.0;
    float gxIn = 0.0, gyIn = 0.0, gzIn = 0.0;
    for (int da = 0; da < 3; da++) {
      int cxOff = c0 + da * csx;
      float sy = 0.0, dsy = 0.0, dsz = 0.0;
      for (int db = 0; db < 3; db++) {
        int cyOff = cxOff + db * cpz;
        float v0 = fetchCoarse(cyOff);
        float v1 = fetchCoarse(cyOff + 1);
        float v2 = fetchCoarse(cyOff + 2);
        float zr = wz.x * v0 + wz.y * v1 + wz.z * v2;
        float zi = dwz.x * v0 + dwz.y * v1 + dwz.z * v2;
        sy += wy[db] * zr;
        dsy += dwy[db] * zr;
        dsz += wy[db] * zi;
      }
      phiIn += wx[da] * sy;
      gxIn += dwx[da] * sy;
      gyIn += wx[da] * dsy;
      gzIn += wx[da] * dsz;
    }

    vec3 maxBox = uCoarseOrigin + vec3(uCoarseDims - 1) * uCoarseSpacing;
    vec3 e = bPt - clamp(bPt, uCoarseOrigin, maxBox);
    float ext2 = dot(e, e);
    vec3 gFold = vec3(gxIn, gyIn, gzIn);
    if (ext2 > 0.0) {
      float invExt = inversesqrt(ext2);
      phiIn += ext2 * invExt;
      gFold = vec3(
        e.x != 0.0 ? e.x * invExt : gxIn,
        e.y != 0.0 ? e.y * invExt : gyIn,
        e.z != 0.0 ? e.z * invExt : gzIn
      );
    }
    outPhi = phiIn;
    outGradWorld = uRot * (gFold * symFlips);

    if (uHasAdjCoarse != 0) {
      float av = 0.0;
      for (int da = 0; da < 3; da++) {
        int cxOff = c0 + da * csx;
        float sy = 0.0;
        for (int db = 0; db < 3; db++) {
          int cyOff = cxOff + db * cpz;
          float fz = wz.x * fetchDCoarse(cyOff) + wz.y * fetchDCoarse(cyOff + 1) + wz.z * fetchDCoarse(cyOff + 2);
          sy += wy[db] * fz;
        }
        av += wx[da] * sy;
      }
      outAdjVal = av;
    }
  }
}

vec3 evalCoarseGradWorld(vec3 pWorld) {
  vec3 dw = pWorld - uCg;
  vec3 bRaw = uPivot + uRotT * dw;
  vec3 symFlips;
  vec3 bPt = sdfFoldBodyPointFull(bRaw, symFlips);

  vec3 uC = (bPt - uCoarseOrigin) * uInvCoarseSpacing;
  int ix, iy, iz;
  vec3 wx, wy, wz, dwxR, dwyR, dwzR;
  quadBasis1D(uC.x, uCoarseDims.x, ix, wx, dwxR);
  quadBasis1D(uC.y, uCoarseDims.y, iy, wy, dwyR);
  quadBasis1D(uC.z, uCoarseDims.z, iz, wz, dwzR);

  vec3 dwx = dwxR * uInvCoarseSpacing.x;
  vec3 dwy = dwyR * uInvCoarseSpacing.y;
  vec3 dwz = dwzR * uInvCoarseSpacing.z;

  int cpy = uCoarseDims.y + 2;
  int cpz = uCoarseDims.z + 2;
  int csx = cpy * cpz;
  int c0 = ix * csx + iy * cpz + iz;

  float gxIn = 0.0, gyIn = 0.0, gzIn = 0.0;
  for (int da = 0; da < 3; da++) {
    int cxOff = c0 + da * csx;
    float sy = 0.0, dsy = 0.0, dsz = 0.0;
    for (int db = 0; db < 3; db++) {
      int cyOff = cxOff + db * cpz;
      float v0 = fetchCoarse(cyOff);
      float v1 = fetchCoarse(cyOff + 1);
      float v2 = fetchCoarse(cyOff + 2);
      float zr = wz.x * v0 + wz.y * v1 + wz.z * v2;
      float zi = dwz.x * v0 + dwz.y * v1 + dwz.z * v2;
      sy += wy[db] * zr;
      dsy += dwy[db] * zr;
      dsz += wy[db] * zi;
    }
    gxIn += dwx[da] * sy;
    gyIn += wx[da] * dsy;
    gzIn += wx[da] * dsz;
  }

  vec3 maxBox = uCoarseOrigin + vec3(uCoarseDims - 1) * uCoarseSpacing;
  vec3 e = bPt - clamp(bPt, uCoarseOrigin, maxBox);
  float ext2 = dot(e, e);
  vec3 gFold = vec3(gxIn, gyIn, gzIn);
  if (ext2 > 0.0) {
    float invExt = inversesqrt(ext2);
    gFold = vec3(
      e.x != 0.0 ? e.x * invExt : gxIn,
      e.y != 0.0 ? e.y * invExt : gyIn,
      e.z != 0.0 ? e.z * invExt : gzIn
    );
  }
  return uRot * (gFold * symFlips);
}

// ============================================================================
// Lighting, Environment, Sky, Water, & Surface Shaders (exact port)
// ============================================================================

void studioLights(vec3 fwd, vec3 right, vec3 upHint, out vec3 lKey, out vec3 lFill, out vec3 lRim) {
  vec3 up = v3Norm(upHint);
  lKey  = v3Norm(right * (-0.64) - fwd * 0.48 + up * 0.58);
  lFill = v3Norm(right * 0.78    - fwd * 0.34 + up * 0.28);
  lRim  = v3Norm(right * 0.42    + fwd * 0.68 + up * 0.56);
}

vec3 oceanSunDir(vec3 fwd, vec3 right, vec3 upHint) {
  vec3 up = v3Norm(upHint);
  vec3 fwdH = v3Norm(fwd - up * dot(fwd, up));
  return v3Norm(fwdH * 0.76 - right * 0.44 + up * 0.48);
}

void sliceTangentBasis(vec3 n, out vec3 u, out vec3 v) {
  vec3 a = abs(n);
  vec3 ref = (a.x >= a.y && a.x >= a.z) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  u = v3Norm(ref - n * dot(ref, n));
  v = v3Norm(cross(n, u));
}

vec3 chiColormap(float chi) {
  float t = clamp(chi, 0.0, 1.0);
  vec3 c0 = vec3(0.06, 0.64, 0.90);
  vec3 c1 = vec3(0.95, 0.94, 0.86);
  vec3 c2 = vec3(0.90, 0.24, 0.12);
  return (t < 0.5) ? mix(c0, c1, clamp(t * 2.0, 0.0, 1.0)) : mix(c1, c2, clamp((t - 0.5) * 2.0, 0.0, 1.0));
}

vec3 adjointColormap(float uRaw) {
  float u = clamp(uRaw, -1.0, 1.0);
  float a = abs(u);
  vec3 mid = vec3(0.84, 0.86, 0.89);
  vec3 posMid = vec3(0.96, 0.64, 0.16);
  vec3 posHi = vec3(0.88, 0.12, 0.08);
  vec3 negMid = vec3(0.14, 0.68, 0.88);
  vec3 negHi = vec3(0.06, 0.26, 0.78);
  vec3 posCol = (a < 0.5) ? mix(mid, posMid, a * 2.0) : mix(posMid, posHi, (a - 0.5) * 2.0);
  vec3 negCol = (a < 0.5) ? mix(mid, negMid, a * 2.0) : mix(negMid, negHi, (a - 0.5) * 2.0);
  return (u >= 0.0) ? posCol : negCol;
}

vec3 skyColor(vec3 rd) {
  float t = clamp(0.55 * rd.z + 0.36, 0.0, 1.0);
  vec3 horizon = vec3(0.56, 0.67, 0.78);
  vec3 zenith = vec3(0.20, 0.35, 0.56);
  return mix(horizon, zenith, t);
}

vec3 oceanSkyColor(vec3 rDir, vec3 lSun) {
  vec3 r = v3Norm(rDir);
  float rz = clamp(r.z, 0.0, 1.0);
  float h1 = 1.0 - rz;
  float h2 = h1 * h1;
  float h4 = h2 * h2;
  float h8 = h4 * h4;

  vec3 zenith = vec3(0.018, 0.095, 0.32);
  vec3 midSky = vec3(0.08, 0.25, 0.56);
  vec3 horizon = vec3(0.54, 0.68, 0.80);
  vec3 rayleigh = mix(mix(zenith, midSky, smoothstep01(h1 * 1.35)), horizon, h4 * 0.82 + h8 * 0.18);

  float invZ = 1.0 / (rz + 0.18);
  float cu = r.x * invZ;
  float cv = r.y * invZ;
  float c1 = sin(cu * 1.7 + cv * 0.9) * cos(cu * 0.8 - cv * 1.5);
  float c2 = sin(cu * 3.4 - cv * 2.1 + 1.2) * cos(cu * 2.2 + cv * 2.9);
  float cMask = smoothstep01((0.55 * c1 + 0.35 * c2 - 0.10) / 0.52) * smoothstep01(rz / 0.15) * (1.0 - 0.40 * rz);
  vec3 withClouds = mix(rayleigh, vec3(0.95, 0.97, 1.0), cMask * 0.28);

  float cosS = max(dot(r, lSun), 0.0);
  float cosS2 = cosS * cosS;
  float cosS4 = cosS2 * cosS2;
  float cosS8 = cosS4 * cosS4;
  float cosS16 = cosS8 * cosS8;
  float cosS32 = cosS16 * cosS16;
  float cosS64 = cosS32 * cosS32;
  vec3 mie = vec3(1.05, 0.88, 0.64) * (0.20 * cosS4 + 0.85 * cosS16);
  vec3 sunCore = vec3(5.5, 4.7, 3.6) * cosS64 + vec3(16.0, 14.0, 11.0) * smoothstep01((cosS - 0.9985) / 0.0012);
  vec3 skyAbove = withClouds + mie + sunCore;

  vec3 darkSea = vec3(0.008, 0.04, 0.10);
  return (r.z >= 0.0) ? skyAbove : mix(horizon, darkSea, clamp(-r.z * 3.8, 0.0, 1.0));
}

float ggxSpecular(vec3 n, vec3 v, vec3 l, float rough) {
  vec3 h = v3Norm(l + v);
  float ndh = max(dot(n, h), 0.0);
  float ndl = max(dot(n, l), 0.0);
  float ndv = max(dot(n, v), 1e-4);
  float a = rough * rough;
  float a2 = a * a;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  float d = a2 / max(PI * denom * denom, 1e-12);
  float k = 0.5 * a;
  float gv = ndv / (ndv * (1.0 - k) + k);
  float gl = ndl / (ndl * (1.0 - k) + k);
  float spec = (d * gv * gl) / max(4.0 * ndv * max(ndl, 1e-4), 1e-6);
  return spec * ndl;
}

vec2 waterMicroGrad(vec3 wp, float sceneScale, float pxWorld) {
  float sc = max(sceneScale, 0.5);
  float l0 = 0.160 * sc;
  float l1 = 0.101 * sc;
  float l2 = 0.064 * sc;
  float l3 = 0.040 * sc;
  float l4 = 0.025 * sc;
  float l5 = 0.016 * sc;

  float r0 = 4.5 * pxWorld / l0; float aa0 = 1.0 / (1.0 + r0 * r0);
  float r1 = 4.5 * pxWorld / l1; float aa1 = 1.0 / (1.0 + r1 * r1);
  float r2 = 4.5 * pxWorld / l2; float aa2 = 1.0 / (1.0 + r2 * r2);
  float r3 = 4.5 * pxWorld / l3; float aa3 = 1.0 / (1.0 + r3 * r3);
  float r4 = 4.5 * pxWorld / l4; float aa4 = 1.0 / (1.0 + r4 * r4);
  float r5 = 4.5 * pxWorld / l5; float aa5 = 1.0 / (1.0 + r5 * r5);

  float cH = (uEnvParams.x > 0.5) ? uEnvPose.x : 1.0;
  float sH = (uEnvParams.x > 0.5) ? uEnvPose.y : 0.0;
  float ex = (uEnvParams.x > 0.5) ? (uEnvPose.z + wp.x * cH - wp.y * sH) : wp.x;
  float ey = (uEnvParams.x > 0.5) ? (uEnvPose.w + wp.x * sH + wp.y * cH) : wp.y;

  float wx = ex + 0.03 * sc * sin(ey * (TWO_PI / (0.35 * sc)));
  float wy = ey + 0.03 * sc * cos(ex * (TWO_PI / (0.31 * sc)));

  float p0 = (TWO_PI / l0) * ( 0.92 * wx + 0.39 * wy);
  float p1 = (TWO_PI / l1) * (-0.54 * wx + 0.84 * wy + 0.7);
  float p2 = (TWO_PI / l2) * (-0.29 * wx - 0.96 * wy + 1.9);
  float p3 = (TWO_PI / l3) * ( 0.79 * wx - 0.61 * wy + 3.1);
  float p4 = (TWO_PI / l4) * ( 0.17 * wx + 0.98 * wy + 4.3);
  float p5 = (TWO_PI / l5) * (-0.98 * wx - 0.19 * wy + 5.7);

  float a0 = 0.0085 * aa0 * cos(p0);
  float a1 = 0.0075 * aa1 * cos(p1);
  float a2 = 0.0065 * aa2 * cos(p2);
  float a3 = 0.0055 * aa3 * cos(p3);
  float a4 = 0.0045 * aa4 * cos(p4);
  float a5 = 0.0035 * aa5 * cos(p5);

  float gxE = 0.92 * a0 - 0.54 * a1 - 0.29 * a2 + 0.79 * a3 + 0.17 * a4 - 0.98 * a5;
  float gyE = 0.39 * a0 + 0.84 * a1 - 0.96 * a2 - 0.61 * a3 + 0.98 * a4 - 0.19 * a5;
  return vec2(gxE * cH + gyE * sH, -gxE * sH + gyE * cH);
}

float waterFoamNoise(vec3 wp, float sceneScale) {
  float s = 1.0 / (0.045 * max(sceneScale, 0.5));
  float cH = (uEnvParams.x > 0.5) ? uEnvPose.x : 1.0;
  float sH = (uEnvParams.x > 0.5) ? uEnvPose.y : 0.0;
  float ex = (uEnvParams.x > 0.5) ? (uEnvPose.z + wp.x * cH - wp.y * sH) : wp.x;
  float ey = (uEnvParams.x > 0.5) ? (uEnvPose.w + wp.x * sH + wp.y * cH) : wp.y;
  float x = ex * s;
  float y = ey * s;
  float n1 = sin(x * 1.1 + y * 0.7) * cos(x * 0.6 - y * 1.3);
  float n2 = sin(x * 2.4 - y * 1.9 + 0.8) * cos(x * 1.8 + y * 2.3);
  float n3 = sin(x * 4.7 + y * 3.8 + 2.1) * cos(x * 3.5 - y * 4.9);
  float v = 0.50 + 0.30 * n1 + 0.22 * n2 + 0.14 * n3;
  return smoothstep01((v - 0.32) / 0.52);
}

vec3 studioEnvColor(vec3 rDir) {
  vec3 r = v3Norm(rDir);
  float rz = r.z;
  vec3 lower = mix(vec3(0.10, 0.20, 0.28), vec3(0.22, 0.32, 0.42), clamp(rz + 1.0, 0.0, 1.0));
  vec3 upper = mix(vec3(0.46, 0.58, 0.72), vec3(0.24, 0.38, 0.58), clamp(rz, 0.0, 1.0));
  vec3 base = (rz >= 0.0) ? upper : lower;

  float horBand = 1.0 - smoothstep01((abs(rz) - 0.02) / 0.11);
  vec3 withHor = mix(base, vec3(0.16, 0.22, 0.30), horBand * 0.58);

  float softZ = smoothstep01((rz - 0.46) / 0.22);
  float softSide = smoothstep01((0.88 - abs(r.y)) / 0.35);
  float topBox = softZ * (0.55 + 0.45 * softSide);
  vec3 withTop = mix(withHor, vec3(1.18, 1.16, 1.12), topBox * 0.72);

  float sideStrip = (1.0 - smoothstep01(abs(rz - 0.24) / 0.08)) * smoothstep01((r.y - 0.25) / 0.45);
  return withTop + vec3(0.32, 0.34, 0.38) * sideStrip;
}

vec3 hullBasePaint(vec3 p, float sceneScale, float pxWorld) {
  float bootHalf = clamp(0.004 * sceneScale, 0.003, 0.025);
  float wlSoft = max(0.65 * bootHalf + pxWorld, 1e-5);
  float wlBlend = smoothstep01(p.z / wlSoft + 0.5);
  vec3 belowWl = vec3(0.10, 0.26, 0.40);
  vec3 aboveWl = vec3(0.84, 0.87, 0.90);
  vec3 bootCol = vec3(0.72, 0.15, 0.11);
  float bootCov = aaLine(p.z - 1.15 * bootHalf, bootHalf, pxWorld);
  return mix(mix(belowWl, aboveWl, wlBlend), bootCol, bootCov);
}

vec3 applyHullLines(vec3 albedo, vec3 p, float lineSpacing, float pxWorld) {
  float spX = max(lineSpacing, 0.05);
  float spY = max(0.25 * spX, 0.02);
  float spZ = max(0.25 * spX, 0.02);

  float fx = fract(p.x / spX);
  float dxL = min(fx, 1.0 - fx) * spX;
  float covX = aaLine(dxL, max(0.011 * spX, 0.65 * pxWorld), pxWorld) * 0.48;

  float fy = fract(p.y / spY);
  float dyL = min(fy, 1.0 - fy) * spY;
  float covY = aaLine(dyL, max(0.016 * spY, 0.55 * pxWorld), pxWorld) * 0.24;

  float fz = fract(p.z / spZ);
  float dzL = min(fz, 1.0 - fz) * spZ;
  float covZ = aaLine(dzL, max(0.016 * spZ, 0.55 * pxWorld), pxWorld) * 0.26;

  vec3 lineInk = vec3(0.10, 0.16, 0.22);
  return mix(albedo, lineInk, max(covX, max(covY, covZ)));
}

vec3 shadeSdfSliceV2(vec3 p, float phi, float epsSdf, float dx, vec3 sliceU, vec3 sliceV, float pxWorld, bool isDiag, bool isFine, float gradNorm) {
  bool inside = phi < 0.0;
  float dxSafe = max(dx, 1e-4);
  float depthScale = max(4.0 * dxSafe, epsSdf * 2.5);
  vec3 baseStd = inside
    ? mix(vec3(0.10, 0.30, 0.48), vec3(0.18, 0.48, 0.68), clamp(-phi / depthScale, 0.0, 1.0))
    : mix(vec3(0.84, 0.90, 0.94), vec3(0.68, 0.79, 0.87), clamp(phi / (2.0 * depthScale), 0.0, 1.0));

  vec3 baseCol = baseStd;
  if (isDiag) {
    vec3 fineTint = isFine ? vec3(0.16, 0.68, 0.54) : vec3(0.36, 0.34, 0.68);
    float eikErr = clamp(abs(gradNorm - 1.0) / 0.20, 0.0, 1.0);
    vec3 diagCol = mix(fineTint, vec3(0.96, 0.22, 0.28), eikErr * 0.75);
    baseCol = mix(baseStd, diagCol, 0.55);
  }

  float chiSl = sdfSmoothstepChi(phi, epsSdf);
  float bandW = clamp(4.0 * chiSl * (1.0 - chiSl), 0.0, 1.0);
  vec3 col1 = mix(baseCol, vec3(0.96, 0.72, 0.16), 0.45 * bandW);

  float fu = fract(dot(p, sliceU) / dxSafe);
  float fv = fract(dot(p, sliceV) / dxSafe);
  float gDist = min(min(fu, 1.0 - fu), min(fv, 1.0 - fv)) * dxSafe;
  float gridCov = aaLine(gDist, 0.028 * dxSafe, pxWorld) * 0.38;
  vec3 col2 = mix(col1, vec3(0.14, 0.20, 0.27), gridCov);

  float extRing = 0.0;
  if (!inside) {
    float period = 0.5 * dxSafe;
    float frac = fract(abs(phi) / period);
    float ringDist = min(frac, 1.0 - frac) * period;
    extRing = aaLine(ringDist, 0.032 * dxSafe, pxWorld) * 0.40;
  }
  vec3 col3 = mix(col2, vec3(0.06, 0.14, 0.22), extRing);
  float minusEpsCov = aaLine(phi + epsSdf, max(0.055 * dxSafe, 0.55 * pxWorld), pxWorld);
  vec3 col3b = mix(col3, vec3(0.12, 0.72, 0.78), minusEpsCov * 0.75);
  float plusEpsCov = aaLine(phi - epsSdf, max(0.075 * dxSafe, 0.70 * pxWorld), pxWorld);
  vec3 col4 = mix(col3b, vec3(0.92, 0.48, 0.04), plusEpsCov * 0.92);
  float zeroCov = aaLine(phi, max(0.095 * dxSafe, 0.85 * pxWorld), pxWorld);
  vec3 col5 = mix(col4, vec3(1.0), zeroCov);

  float wlCov = aaLine(p.z, max(0.075 * dxSafe, 0.70 * pxWorld), pxWorld);
  return mix(col5, vec3(0.08, 0.62, 0.90), wlCov * 0.90);
}

vec3 shadeHullSurfaceV2(
  vec3 p, vec3 nWorld, vec3 rd, vec3 lKey, vec3 lFill, vec3 lRim, float ao, float shadow,
  float sceneScale, float pxWorld, int mode, bool showLines, float lineSpacing,
  bool isFine, float gradNorm, float blockDist, float adjVal, float adjScale
) {
  vec3 n = v3Norm(nWorld);
  vec3 hVec = v3Norm(lKey - rd);
  vec3 refl = v3Norm(rd - n * (2.0 * dot(rd, n)));

  float ndlKey = max(dot(n, lKey), 0.0);
  float ndlFill = max(dot(n, lFill), 0.0);
  float ndlRim = max(dot(n, lRim), 0.0);
  float ndv = max(dot(n, -rd), 0.0);
  float spec = max(dot(n, hVec), 0.0);
  float spec2 = spec * spec;
  float spec4 = spec2 * spec2;
  float spec8 = spec4 * spec4;
  float specBroad = spec8 * spec8; // spec^16
  float specCoat = specBroad * specBroad * specBroad * specBroad; // spec^64
  float omv = clamp(1.0 - ndv, 0.0, 1.0);
  float omv2 = omv * omv;
  float fres = 0.04 + 0.96 * (omv * omv2 * omv2);

  if (mode == 3) {
    float zProj = refl.z * 0.80 + refl.y * 0.48 + refl.x * 0.36;
    float zWave = sin(zProj * 18.0 * PI);
    float zStripe = smoothstep01(zWave * 3.4 + 0.5);
    vec3 zDark = vec3(0.06, 0.08, 0.11);
    vec3 zLight = vec3(0.92, 0.94, 0.96);
    return mix(zDark, zLight, zStripe) * (0.56 + 0.30 * ao + 0.18 * ndlKey * shadow)
      + studioEnvColor(refl) * (0.22 * fres * ao);
  }

  vec3 rawAlbedo;
  if (mode == 5) {
    float adjNorm = clamp(adjVal / max(adjScale, 1e-12), -1.0, 1.0);
    vec3 adjBase = adjointColormap(adjNorm);
    float af = fract(abs(adjNorm) * 4.0);
    float aContour = (1.0 - smoothstep01((min(af, 1.0 - af) - 0.025) / 0.035))
      * smoothstep01((abs(adjNorm) - 0.08) / 0.06);
    float adjWl = aaLine(p.z, max(0.0025 * sceneScale, 0.6 * pxWorld), pxWorld);
    rawAlbedo = mix(mix(adjBase, vec3(0.08, 0.10, 0.14), aContour * 0.38), vec3(1.0), adjWl * 0.55);
  } else if (mode == 4) {
    vec3 levelCol = isFine ? vec3(0.12, 0.64, 0.50) : vec3(0.32, 0.34, 0.72);
    float eikErr = abs(gradNorm - 1.0);
    float errLo = clamp(eikErr / 0.08, 0.0, 1.0);
    float errHi = clamp((eikErr - 0.08) / 0.14, 0.0, 1.0);
    vec3 errCol = mix(mix(levelCol, vec3(0.98, 0.84, 0.12), errLo * 0.85), vec3(0.95, 0.14, 0.12), errHi);
    float blkEdge = (isFine && blockDist >= 0.0) ? (aaLine(blockDist, 0.65 * pxWorld, pxWorld) * 0.55) : 0.0;
    rawAlbedo = mix(errCol, vec3(0.05, 0.07, 0.10), blkEdge);
  } else {
    rawAlbedo = hullBasePaint(p, sceneScale, pxWorld);
  }

  vec3 albedo = showLines ? applyHullLines(rawAlbedo, p, lineSpacing, pxWorld) : rawAlbedo;
  vec3 envRefl = studioEnvColor(refl);
  vec3 skyAmb = vec3(0.42, 0.54, 0.68) * (0.5 + 0.5 * n.z);
  vec3 waterBounce = vec3(0.16, 0.30, 0.40) * (0.5 - 0.5 * n.z);
  float keyTerm = 0.78 * ndlKey * shadow;
  float fillTerm = 0.22 * ndlFill * ao;
  vec3 lit = albedo * (0.32 * (skyAmb + waterBounce) * ao + vec3(keyTerm + fillTerm));
  vec3 iblSpec = envRefl * (0.28 * fres * ao);
  vec3 directSpec = vec3(1.0, 0.98, 0.95) * ((0.30 * specCoat + 0.07 * specBroad) * shadow + 0.18 * ndlRim * fres * ao);
  return lit + iblSpec + directSpec;
}

vec3 shadeHullReflected(vec3 p, vec3 nWorld, vec3 lSun, float sceneScale) {
  vec3 n = v3Norm(nWorld);
  float ndl = max(dot(n, lSun), 0.0);
  vec3 albedo = hullBasePaint(p, sceneScale, 0.004 * sceneScale);
  vec3 skyAmb = vec3(0.30, 0.44, 0.62) * (0.5 + 0.5 * n.z) + vec3(0.08, 0.18, 0.26) * (0.5 - 0.5 * n.z);
  vec3 sunTint = vec3(1.12, 1.05, 0.94) * (0.85 * ndl);
  return albedo * (0.42 * skyAmb + sunTint);
}

vec3 shadeVoxelCubeV2(vec3 hitPt, vec3 cellOrigin, float dx, vec3 faceNormal, vec3 lKey, vec3 lFill, float chi, float pxWorld) {
  float ndl = max(dot(faceNormal, lKey), 0.0);
  float ndf = max(dot(faceNormal, lFill), 0.0);
  vec3 uvw = clamp((hitPt - cellOrigin) / dx, 0.0, 1.0);
  vec3 d = min(uvw, 1.0 - uvw);
  float dMin1 = min(d.x, min(d.y, d.z));
  float dMax1 = max(d.x, max(d.y, d.z));
  float dMidWorld = ((d.x + d.y + d.z) - dMin1 - dMax1) * dx;
  float edgeCov = aaLine(dMidWorld, max(0.045 * dx, 0.55 * pxWorld), pxWorld);
  vec3 baseCol = chiColormap(chi) * (0.36 + 0.60 * ndl + 0.18 * ndf);
  return mix(baseCol, vec3(0.06, 0.09, 0.13), edgeCov * 0.72);
}

bool evalDistantShoreline(vec3 ro, vec3 rd, float tLimit, vec3 lSun, float sceneScale, out vec3 outCol, out float outT);
float evalBuoyWaterFoam(vec3 wp);

vec3 shadeWaterSurface(
  vec3 col, vec3 ro, vec3 rd, vec3 wp, vec3 nWaveMacro, vec3 lSun, float tWater, float tObj, bool hasHit,
  float phiHullAtW, vec3 reflCol, bool hasRefl, float reflFade, float sceneScale, float pxWorld,
  bool hasWaves, float waveMaxAmp, bool showGrid
) {
  vec2 mGrad = waterMicroGrad(wp, sceneScale, pxWorld);
  float microAmt = hasWaves ? 0.70 : 0.65;
  float macroBoost = hasWaves ? 1.85 : 1.0;
  vec3 n = v3Norm(vec3(
    macroBoost * nWaveMacro.x - microAmt * mGrad.x,
    macroBoost * nWaveMacro.y - microAmt * mGrad.y,
    nWaveMacro.z
  ));

  vec3 viewDir = -rd;
  float ndv = clamp(max(dot(n, viewDir), 0.0), 0.0, 1.0);
  float omv = clamp(1.0 - ndv, 0.0, 1.0);
  float omv2 = omv * omv;
  float fres = clamp(0.020 + 0.980 * (omv * omv2 * omv2), 0.0, 1.0);

  float subDist = hasHit ? max(tObj - tWater, 0.0) / max(sceneScale, 0.5) : 6.0;
  vec3 tr = exp(vec3(-2.20, -0.72, -0.42) * subDist);

  float elevNorm = hasWaves ? clamp(wp.z / max(waveMaxAmp, 1e-4), -1.0, 1.0) : 0.0;
  vec3 deepOcean = vec3(0.004, 0.026, 0.068);
  vec3 sunlitOcean = vec3(0.010, 0.088, 0.155);
  float ndlMacro = max(dot(n, lSun), 0.0);
  vec3 oceanBody = mix(deepOcean, sunlitOcean, clamp(0.20 + 0.80 * ndlMacro, 0.0, 1.0));

  float crestSss = 0.0;
  if (hasWaves) {
    float fwdScatter = clamp(dot(rd, lSun) * 0.5 + 0.5, 0.0, 1.0);
    float sssPow = fwdScatter * fwdScatter * (0.40 + 0.60 * omv);
    crestSss = smoothstep01((elevNorm + 0.05) / 0.70) * sssPow;
  }
  vec3 volumeCol = oceanBody + vec3(0.02, 0.28, 0.28) * (crestSss * 0.85);
  vec3 refractedCol = volumeCol + (col - volumeCol) * tr;

  vec3 reflDir = v3Norm(rd - n * (2.0 * dot(rd, n)));
  vec3 skyRefl = oceanSkyColor(reflDir, lSun);
  vec3 shoreReflCol;
  float shoreReflT;
  if (evalDistantShoreline(wp, reflDir, 1e9, lSun, sceneScale, shoreReflCol, shoreReflT)) {
    skyRefl = mix(skyRefl, shoreReflCol, 0.68);
  }
  vec3 envWithHull = hasRefl ? mix(skyRefl, reflCol, reflFade * 0.88) : skyRefl;

  vec3 waterBase = mix(refractedCol, envWithHull, fres);

  vec3 sunCol = vec3(2.20, 1.95, 1.55);
  float specSharp = ggxSpecular(n, viewDir, lSun, 0.042) * 0.55;
  float specBroad = ggxSpecular(n, viewDir, lSun, 0.140) * 0.22;
  vec3 waterLit = waterBase + sunCol * ((specSharp + specBroad) * (0.30 + 0.70 * fres));

  float contactZone = max(0.040 * sceneScale, 0.035);
  float contactAo = 1.0 - 0.28 * (1.0 - smoothstep01(max(phiHullAtW, 0.0) / contactZone));
  float fNoise = waterFoamNoise(wp, sceneScale);
  float wlBand = max(0.018 * sceneScale, 1.5 * pxWorld);
  float wlProx = 1.0 - smoothstep01(abs(phiHullAtW) / wlBand);
  float bowBoost = hasWaves ? (0.55 + 0.75 * smoothstep01((elevNorm + 0.12) / 0.55)) : 0.45;
  float wlFoam = clamp(wlProx * (0.35 + 0.65 * fNoise) * bowBoost, 0.0, 1.0);

  float crestFoam = 0.0;
  if (hasWaves) {
    float macroSlope = sqrt(max(1.0 - clamp(nWaveMacro.z, 0.0, 1.0), 0.0));
    crestFoam = smoothstep01((elevNorm - 0.34) / 0.42) * smoothstep01((macroSlope - 0.035) / 0.07) * fNoise * 0.55;
  }
  float buoyFoam = evalBuoyWaterFoam(wp);
  float foamAmt = clamp(max(max(wlFoam, crestFoam), buoyFoam), 0.0, 0.90);
  vec3 foamLit = vec3(0.88, 0.93, 0.96) * (0.45 + 0.65 * max(dot(n, lSun), 0.0));
  vec3 withFoam = mix(waterLit * contactAo, foamLit, foamAmt);

  vec3 wCol = withFoam;
  if (showGrid && !hasWaves) {
    float gridSp = clamp(0.12 * sceneScale, 0.10, 1.0);
    float fx = fract(wp.x / gridSp);
    float fy = fract(wp.y / gridSp);
    float gd = min(min(fx, 1.0 - fx), min(fy, 1.0 - fy)) * gridSp;
    float gl = aaLine(gd, 0.010 * gridSp, pxWorld) * 0.14;
    wCol = mix(withFoam, vec3(0.42, 0.68, 0.82), gl);
  }

  float fogScale = max(36.0 * sceneScale, 65.0);
  float fog = 1.0 - exp(-tWater / fogScale);
  vec3 horCol = oceanSkyColor(vec3(rd.x, rd.y, 0.004), lSun);
  return mix(wCol, horCol, fog * 0.90);
}

vec3 underwaterBgColor(vec3 rd, vec3 lSun) {
  vec3 r = v3Norm(rd);
  vec3 shallowCol = vec3(0.032, 0.165, 0.255);
  vec3 midCol     = vec3(0.012, 0.078, 0.155);
  vec3 abyssCol   = vec3(0.004, 0.024, 0.062);
  float up = clamp(r.z, -1.0, 1.0);
  vec3 grad = (up >= 0.0)
    ? mix(midCol, shallowCol, smoothstep01(up / 0.55))
    : mix(midCol, abyssCol, smoothstep01((-up) / 0.70));
  float cosS = max(dot(r, lSun), 0.0);
  vec3 sunScatter = vec3(0.025, 0.12, 0.16) * (cosS * cosS * cosS * cosS);
  return grad + sunScatter;
}

vec3 shadeWaterUnderside(
  vec3 col, vec3 ro, vec3 rd, vec3 wp, vec3 nWaveMacro, vec3 lSun, float tWater, float tObj, bool hasHit,
  float phiHullAtW, vec3 reflCol, bool hasRefl, float reflFade, float sceneScale, float pxWorld,
  bool hasWaves, float waveMaxAmp, bool showGrid
) {
  vec2 mGrad = waterMicroGrad(wp, sceneScale, pxWorld);
  float microAmt = hasWaves ? 0.65 : 0.55;
  float macroBoost = hasWaves ? 1.85 : 1.0;
  vec3 nUp = v3Norm(vec3(
    macroBoost * nWaveMacro.x - microAmt * mGrad.x,
    macroBoost * nWaveMacro.y - microAmt * mGrad.y,
    nWaveMacro.z
  ));
  vec3 nDown = -nUp;

  // Water (n=1.333) -> Air (n=1.0) refraction (Snell's window + Total Internal Reflection)
  vec3 refrAir = refract(rd, nDown, 1.333);
  bool hasWindow = dot(refrAir, refrAir) > 1e-4;

  // Reflected underwater environment (visible strongly outside Snell's window via TIR)
  vec3 reflDir = v3Norm(rd - nDown * (2.0 * dot(rd, nDown)));
  vec3 uwRefl = underwaterBgColor(reflDir, lSun);
  float elevNorm = hasWaves ? clamp(wp.z / max(waveMaxAmp, 1e-4), -1.0, 1.0) : 0.0;
  float slopeTint = clamp(1.0 - nUp.z, 0.0, 1.0);
  // Subtle silvery-teal wave underside relief so crests & troughs read clearly under TIR
  vec3 tirBody = uwRefl * (1.15 + 0.55 * max(dot(nUp, lSun), 0.0))
    + vec3(0.03, 0.17, 0.22) * (0.28 + 0.45 * clamp(elevNorm * 0.5 + 0.5, 0.0, 1.0) + 0.65 * slopeTint);
  if (hasRefl) {
    tirBody = mix(tirBody, reflCol * vec3(0.65, 0.88, 0.94), reflFade * 0.72);
  }

  vec3 surfCol;
  if (hasWindow) {
    vec3 refrDir = v3Norm(refrAir);
    float cosT = clamp(dot(refrDir, nUp), 0.0, 1.0);
    float om = 1.0 - cosT;
    float om2 = om * om;
    float fres = clamp(0.020 + 0.980 * (om * om2 * om2), 0.0, 1.0);

    vec3 skyThrough = oceanSkyColor(refrDir, lSun);
    // Keep above-water hull/strut visible through Snell's window
    vec3 aboveCol = hasHit ? mix(col, skyThrough, 0.12) : skyThrough;
    // Slight teal tint from crossing the air-water interface
    aboveCol *= vec3(0.88, 0.97, 1.0);

    // Bright refracted sun shimmer through ripples inside Snell's window
    float sunAlign = max(dot(refrDir, lSun), 0.0);
    float s2 = sunAlign * sunAlign;
    float s8 = s2 * s2 * s2 * s2;
    vec3 sunGlint = vec3(1.4, 1.3, 1.1) * (0.35 * s8 * s8);

    surfCol = mix(aboveCol + sunGlint, tirBody, fres);
  } else {
    // Total internal reflection outside ~48.6 deg critical angle
    vec3 sunSpec = vec3(0.45, 0.85, 0.95) * (ggxSpecular(nDown, -rd, v3Norm(vec3(lSun.x, lSun.y, -abs(lSun.z))), 0.16) * 0.55);
    surfCol = tirBody + sunSpec;
  }

  // Backlit waterline & crest foam visible from below
  float fNoise = waterFoamNoise(wp, sceneScale);
  float wlBand = max(0.020 * sceneScale, 1.5 * pxWorld);
  float wlProx = 1.0 - smoothstep01(abs(phiHullAtW) / wlBand);
  float wlFoam = clamp(wlProx * (0.40 + 0.60 * fNoise) * 0.72, 0.0, 1.0);
  float crestFoam = 0.0;
  if (hasWaves) {
    float macroSlope = sqrt(max(1.0 - clamp(nWaveMacro.z, 0.0, 1.0), 0.0));
    crestFoam = smoothstep01((elevNorm - 0.34) / 0.42) * smoothstep01((macroSlope - 0.035) / 0.07) * fNoise * 0.45;
  }
  float foamAmt = clamp(max(wlFoam, crestFoam), 0.0, 0.85);
  vec3 foamBelow = vec3(0.76, 0.90, 0.96) * (0.55 + 0.45 * max(dot(nUp, lSun), 0.0));
  vec3 withFoam = mix(surfCol, foamBelow, foamAmt);

  if (showGrid && !hasWaves) {
    float gridSp = clamp(0.12 * sceneScale, 0.10, 1.0);
    float fx = fract(wp.x / gridSp);
    float fy = fract(wp.y / gridSp);
    float gd = min(min(fx, 1.0 - fx), min(fy, 1.0 - fy)) * gridSp;
    float gl = aaLine(gd, 0.010 * gridSp, pxWorld) * 0.16;
    withFoam = mix(withFoam, vec3(0.42, 0.78, 0.90), gl);
  }

  // Gentle underwater Beer-Lambert absorption & distance fog from camera to surface
  float uwDist = max(tWater, 0.0) / max(sceneScale, 0.5);
  vec3 tr = exp(vec3(-0.36, -0.14, -0.08) * uwDist);
  vec3 uwFogCol = underwaterBgColor(vec3(rd.x, rd.y, max(rd.z, 0.02)), lSun);
  float fog = 1.0 - exp(-tWater / max(18.0 * sceneScale, 30.0));
  return mix(uwFogCol + (withFoam - uwFogCol) * tr, uwFogCol, fog * 0.82);
}

vec3 shadeStudioFloor(vec3 col, vec3 fp, vec3 rd, float tFloor, float phiHullAtF, float sceneScale, float pxWorld) {
  vec3 floorBase = vec3(0.52, 0.61, 0.70);
  float shSoft = max(0.20 * sceneScale, 0.15);
  float shFloor = 0.44 + 0.56 * smoothstep01((phiHullAtF - 0.01 * sceneScale) / shSoft);
  vec3 shadowed = floorBase * shFloor;

  float gridSp = clamp(0.15 * sceneScale, 0.15, 1.0);
  float fx = fract(fp.x / gridSp);
  float fy = fract(fp.y / gridSp);
  float gd = min(min(fx, 1.0 - fx), min(fy, 1.0 - fy)) * gridSp;
  float gl = aaLine(gd, 0.010 * gridSp, pxWorld) * 0.10;
  vec3 fCol = mix(shadowed, vec3(0.32, 0.40, 0.48), gl);

  float fadeDist = max(5.0 * sceneScale, 10.0);
  float u = clamp(1.0 - clamp(tFloor / fadeDist, 0.0, 1.0), 0.0, 1.0);
  return mix(col, fCol, u * u);
}

// ============================================================================
// Bilinear 2D Free-Surface Wave Evaluation with Smooth Outer-10% Domain Taper
// ============================================================================

float sampleWaveEta(float x, float y) {
  int nx = uWaveDims.x;
  int ny = uWaveDims.y;
  if (nx < 2 || ny < 2) return 0.0;

  float yEff = (uWaveSymY != 0) ? (abs(y - uWaveOrigin.y) + uWaveOrigin.y) : y;
  float maxX = float(nx - 1);
  float maxY = float(ny - 1);
  float ux = (x - uWaveOrigin.x) / max(uWaveSpacing.x, 1e-6);
  float uy = (yEff - uWaveOrigin.y) / max(uWaveSpacing.y, 1e-6);
  if (ux < 0.0 || ux > maxX || uy < 0.0 || uy > maxY) {
    return 0.0;
  }

  float uxC = clamp(ux, 0.0, maxX);
  float uyC = clamp(uy, 0.0, maxY);
  int ix0 = clamp(int(floor(uxC)), 0, nx - 2);
  int iy0 = clamp(int(floor(uyC)), 0, ny - 2);
  float fx = clamp(uxC - float(ix0), 0.0, 1.0);
  float fy = clamp(uyC - float(iy0), 0.0, 1.0);

  float txLo = smoothstep01(uxC / max(0.10 * maxX, 1.0));
  float txHi = smoothstep01((maxX - uxC) / max(0.10 * maxX, 1.0));
  float tyLo = (uWaveSymY != 0) ? 1.0 : smoothstep01(uyC / max(0.10 * maxY, 1.0));
  float tyHi = smoothstep01((maxY - uyC) / max(0.10 * maxY, 1.0));
  float edgeW = txLo * txHi * tyLo * tyHi;

  float v00 = fetchWaveSample(ix0,     iy0);
  float v10 = fetchWaveSample(ix0 + 1, iy0);
  float v01 = fetchWaveSample(ix0,     iy0 + 1);
  float v11 = fetchWaveSample(ix0 + 1, iy0 + 1);
  float a = mix(v00, v10, fx);
  float b = mix(v01, v11, fx);
  return mix(a, b, fy) * edgeW * uWaveAmpScale;
}

// Smooth C1 analytical wave normal via 2D quadratic B-spline (9 texel fetches, zero bilinear facet seams).
vec3 sampleWaveNormalC1(float x, float y) {
  int nx = uWaveDims.x;
  int ny = uWaveDims.y;
  if (nx < 3 || ny < 3) return vec3(0.0, 0.0, 1.0);

  bool flippedY = (uWaveSymY != 0) && (y < uWaveOrigin.y);
  float yEff = flippedY ? (2.0 * uWaveOrigin.y - y) : y;
  float maxX = float(nx - 1);
  float maxY = float(ny - 1);
  float invDx = 1.0 / max(uWaveSpacing.x, 1e-6);
  float invDy = 1.0 / max(uWaveSpacing.y, 1e-6);
  float ux = (x - uWaveOrigin.x) * invDx;
  float uy = (yEff - uWaveOrigin.y) * invDy;
  if (ux < 0.0 || ux > maxX || uy < 0.0 || uy > maxY) {
    return vec3(0.0, 0.0, 1.0);
  }

  int ix, iy;
  vec3 wx, wy, dwx, dwy;
  quadBasis1D(ux, nx, ix, wx, dwx);
  quadBasis1D(uy, ny, iy, wy, dwy);

  float uxC = clamp(ux, 0.0, maxX);
  float uyC = clamp(uy, 0.0, maxY);
  float txLo = smoothstep01(uxC / max(0.10 * maxX, 1.0));
  float txHi = smoothstep01((maxX - uxC) / max(0.10 * maxX, 1.0));
  float tyLo = (uWaveSymY != 0) ? 1.0 : smoothstep01(uyC / max(0.10 * maxY, 1.0));
  float tyHi = smoothstep01((maxY - uyC) / max(0.10 * maxY, 1.0));
  float edgeW = txLo * txHi * tyLo * tyHi;

  float dEx = 0.0;
  float dEy = 0.0;
  for (int da = 0; da < 3; da++) {
    int sx = clamp(ix + da - 1, 0, nx - 1);
    float rowVal = 0.0;
    float rowDy = 0.0;
    for (int db = 0; db < 3; db++) {
      int rawSy = iy + db - 1;
      int sy = (uWaveSymY != 0 && rawSy < 0) ? min(-rawSy, ny - 1) : clamp(rawSy, 0, ny - 1);
      float v = fetchWaveSample(sx, sy);
      rowVal += wy[db] * v;
      rowDy += dwy[db] * v;
    }
    dEx += dwx[da] * rowVal;
    dEy += wx[da] * rowDy;
  }

  float scale = edgeW * uWaveAmpScale;
  dEx *= invDx * scale;
  dEy *= invDy * scale * (flippedY ? -1.0 : 1.0);
  return v3Norm(vec3(-dEx, -dEy, 1.0));
}

// ============================================================================
// Tone Mapping & sRGB Transfer (exact Narkowicz ACES + IEC 61966-2-1)
// ============================================================================

float linearToSrgb1(float x) {
  float xc = clamp(x, 0.0, 1.0);
  return (xc <= 0.0031308) ? clamp(12.92 * xc, 0.0, 1.0) : clamp(1.055 * pow(xc, 1.0 / 2.4) - 0.055, 0.0, 1.0);
}

vec3 linearToDisplay(vec3 c) {
  vec3 x = max(c, vec3(0.0)) * 1.12;
  vec3 tm = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
  return vec3(linearToSrgb1(tm.x), linearToSrgb1(tm.y), linearToSrgb1(tm.z));
}

// ============================================================================
// 3D DDA Helper for Mode 1 (Cut-Cell Voxels)
// ============================================================================

void ddaResetAt(vec3 ro, vec3 rd, float tAt, vec3 boxMin, float dx, vec3 invD, out ivec3 ijk, out vec3 tMax) {
  vec3 p = ro + rd * (tAt + 1e-4 * dx);
  ijk = ivec3(floor(clamp((p - boxMin) / dx, 0.0, 2000.0)));
  tMax = vec3(
    abs(rd.x) > 1e-6 ? (boxMin.x + float(ijk.x + (rd.x >= 0.0 ? 1 : 0)) * dx - ro.x) * invD.x : 1e9,
    abs(rd.y) > 1e-6 ? (boxMin.y + float(ijk.y + (rd.y >= 0.0 ? 1 : 0)) * dx - ro.y) * invD.y : 1e9,
    abs(rd.z) > 1e-6 ? (boxMin.z + float(ijk.z + (rd.z >= 0.0 ? 1 : 0)) * dx - ro.z) * invD.z : 1e9
  );
}

vec3 voxelBoxFaceNormal(vec3 vp, vec3 cOrg, float dx) {
  vec3 rel = vp - (cOrg + vec3(0.5 * dx));
  vec3 a = abs(rel);
  if (a.x >= a.y && a.x >= a.z) return vec3(rel.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0);
  if (a.y >= a.z) return vec3(0.0, rel.y >= 0.0 ? 1.0 : -1.0, 0.0);
  return vec3(0.0, 0.0, rel.z >= 0.0 ? 1.0 : -1.0);
}

// ============================================================================
// Volumetric Propwash (5-blade helical tip vortices + hub core + swirling jet)
// ============================================================================

// ============================================================================
// Analytic 3D NACA 0015 Spade Rudder in the Propwash (stationary, helm-angled)
// ============================================================================

float evalRudderSdf(vec3 p, out int matId) {
  float xPiv = uRudderParams.x;
  float cMean = max(uRudderParams.y, 0.04);
  float helm = uRudderParams.z;
  float zMin = uRudderZ.x;
  float zMax = uRudderZ.y;
  float stockTop = uRudderZ.z;
  float yPiv = uRudderZ.w;

  // Transform point into rudder-aligned local frame (lx along chord from pivot, ly normal to chord)
  float ch = cos(helm);
  float sh = sin(helm);
  float dx = p.x - xPiv;
  float dy = p.y - yPiv;
  float lx = dx * ch + dy * sh;
  float ly = -dx * sh + dy * ch;

  // Tapered spanwise chord: wider at top root (1.08 c), narrower at bottom tip (0.84 c)
  float spanH = max(zMax - zMin, 0.05);
  float zFrac = clamp((p.z - zMin) / spanH, 0.0, 1.0);
  float cLoc = cMean * mix(0.84, 1.08, zFrac);
  // Pivot sits at 28% chord from leading edge
  float xLE = -0.28 * cLoc;
  float u = clamp((lx - xLE) / cLoc, 0.0, 1.0);

  // NACA 0015 analytic half-thickness distribution
  float su = sqrt(max(u, 1e-5));
  float halfT = 0.75 * cLoc * (0.2969 * su - 0.1260 * u - 0.3516 * u * u + 0.2843 * u * u * u - 0.1015 * u * u * u * u);
  halfT = max(halfT, 0.0022 * cMean);

  // 2D distance to foil chord box in (lx, ly)
  float dLead = xLE - lx;
  float dTrail = lx - (xLE + cLoc);
  float dX = max(dLead, dTrail);
  float dY = abs(ly) - halfT;
  float d2D = (dX > 0.0) ? length(vec2(dX, max(dY, 0.0))) : max(dX, dY);
  // Vertical span bounds with smooth lower-tip rounding
  float dZ = max(zMin - p.z, p.z - zMax);
  float dBlade = min(max(d2D, dZ), 0.0) + length(max(vec2(d2D, dZ), 0.0)) - 0.004 * cMean;

  // Cylindrical stainless rudder stock rising from quarter-chord pivot through the waterline
  float rStock = 0.092 * cMean;
  float zStockMid = 0.5 * (zMax - 0.02 + stockTop);
  float zStockHalf = 0.5 * max(stockTop - (zMax - 0.02), 0.02);
  vec2 dSt = abs(vec2(length(vec2(dx, dy)), p.z - zStockMid)) - vec2(rStock, zStockHalf);
  float dStock = min(max(dSt.x, dSt.y), 0.0) + length(max(dSt, 0.0));

  if (dStock < dBlade) {
    matId = 1;
    return dStock;
  }
  matId = 0;
  return dBlade;
}

vec3 evalRudderNormal(vec3 p) {
  float e = max(0.0025 * uRudderParams.y, 1e-4);
  int md;
  vec2 k = vec2(1.0, -1.0);
  return v3Norm(
    k.xyy * evalRudderSdf(p + k.xyy * e, md) +
    k.yyx * evalRudderSdf(p + k.yyx * e, md) +
    k.yxy * evalRudderSdf(p + k.yxy * e, md) +
    k.xxx * evalRudderSdf(p + k.xxx * e, md)
  );
}

bool tracePropRudder(
  vec3 ro,
  vec3 rd,
  float tLimit,
  vec3 lKey,
  vec3 lFill,
  vec3 lRim,
  out float outT,
  out vec3 outCol
) {
  outT = tLimit;
  outCol = vec3(0.0);
  if (uRudderParams.w < 0.5 || uMode != 0) return false;

  float xPiv = uRudderParams.x;
  float cMean = max(uRudderParams.y, 0.04);
  float yPiv = uRudderZ.w;
  float pad = cMean * 1.15;
  vec3 bLo = vec3(xPiv - 0.45 * pad, yPiv - 0.65 * pad, uRudderZ.x - 0.03);
  vec3 bHi = vec3(xPiv + 0.95 * pad, yPiv + 0.65 * pad, uRudderZ.z + 0.03);
  vec2 span = rayBoxHit(ro, rd, bLo, bHi);
  float t0 = max(span.x, 0.001);
  float t1 = min(span.y, tLimit);
  if (t1 <= t0) return false;

  float t = t0;
  int matHit = 0;
  bool hitR = false;
  for (int i = 0; i < 48; i++) {
    if (t > t1) break;
    vec3 p = ro + rd * t;
    float d = evalRudderSdf(p, matHit);
    if (d < 0.0012 * cMean) {
      hitR = true;
      break;
    }
    t += d * 0.88;
  }
  if (!hitR || t >= tLimit) return false;

  vec3 hp = ro + rd * t;
  vec3 n = evalRudderNormal(hp);
  vec3 refl = v3Norm(rd - n * (2.0 * dot(rd, n)));
  vec3 hVec = v3Norm(lKey - rd);
  float ndlKey = max(dot(n, lKey), 0.0);
  float ndlFill = max(dot(n, lFill), 0.0);
  float ndlRim = max(dot(n, lRim), 0.0);
  float ndv = max(dot(n, -rd), 0.0);
  float omv = clamp(1.0 - ndv, 0.0, 1.0);
  float fres = 0.06 + 0.94 * (omv * omv * omv * omv * omv);
  float spec = pow(max(dot(n, hVec), 0.0), 48.0);

  // Brushed marine steel/bronze rudder blade + polished stainless stock shaft
  vec3 alb = (matHit == 1) ? vec3(0.70, 0.74, 0.78) : vec3(0.24, 0.42, 0.56);
  // Subtle crisp painted red leading-edge stripe to highlight rudder helm angle visually
  float ch = cos(uRudderParams.z);
  float sh = sin(uRudderParams.z);
  float lx = (hp.x - xPiv) * ch + (hp.y - yPiv) * sh;
  if (matHit == 0 && lx < -0.16 * cMean) {
    alb = mix(alb, vec3(0.78, 0.20, 0.14), 0.72);
  }
  vec3 skyAmb = vec3(0.36, 0.50, 0.64) * (0.5 + 0.5 * n.z)
    + vec3(0.10, 0.26, 0.36) * (0.5 - 0.5 * n.z);
  vec3 lit = alb * (0.34 * skyAmb + vec3(0.82 * ndlKey + 0.24 * ndlFill))
    + studioEnvColor(refl) * (0.30 * fres)
    + vec3(1.0, 0.98, 0.94) * (0.36 * spec + 0.18 * ndlRim * fres);

  outT = t;
  outCol = lit;
  return true;
}

vec3 compositePropwash(
  vec3 colIn,
  vec3 ro,
  vec3 rd,
  float tLimit,
  vec3 lKey,
  vec2 fragCoord
) {
  if (uPropParams.x <= 0.0 || uMode != 0) return colIn;

  float R = uPropParams.x;
  float pitch = max(uPropParams.y, 0.05);
  float ct = max(uPropParams.z, 0.0);
  float wakeLen = max(uPropParams.w, 0.2);
  float blades = max(uPropSpin.x, 1.0);
  float spinAng = uPropSpin.y;
  float tipPhase = uPropSpin.z;

  bool hasRudder = uRudderParams.w > 0.5;
  float xRudRel = hasRudder ? (uRudderParams.x - uPropOrigin.x) : 1e6;
  float cRud = max(uRudderParams.y, 0.05);
  float helm = hasRudder ? uRudderParams.z : 0.0;
  float deflSlope = hasRudder ? tan(0.72 * helm) : 0.0;

  float inflowLen = 0.55 * wakeLen;
  float rBound = R * 1.95;
  float rBoundY = rBound + (hasRudder ? abs(deflSlope) * wakeLen * 1.15 : 0.0);
  vec3 bLo = uPropOrigin + vec3(-inflowLen, -rBoundY, -rBound);
  vec3 bHi = uPropOrigin + vec3(wakeLen, rBoundY, rBound);
  vec2 pSpan = rayBoxHit(ro, rd, bLo, bHi);
  float pt0 = max(pSpan.x, 0.0);
  float pt1 = min(pSpan.y, tLimit);
  if (pt1 <= pt0) return colIn;

  float aInd = 0.5 * (sqrt(1.0 + ct) - 1.0);
  float kHelix = TWO_PI / pitch;
  const int PW_STEPS = 112;
  float dtP = (pt1 - pt0) / float(PW_STEPS);
  float pwJitter = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
  vec3 pwAccum = vec3(0.0);
  float pwTrans = 1.0;

  for (int i = 0; i < PW_STEPS; i++) {
    if (pwTrans < 0.03) break;
    float tp = pt0 + (float(i) + pwJitter) * dtP;
    vec3 pp = ro + rd * tp;
    if (uShowWater != 0 && pp.z > 0.006) continue;
    float xr = pp.x - uPropOrigin.x;
    if (xr < -inflowLen || xr > wakeLen) continue;

    // --- Upstream accelerating Rankine streamtube inflow (xr < 0) ---
    if (xr < 0.0) {
      vec2 yzIn = pp.yz - uPropOrigin.yz;
      float rIn = length(yzIn);
      float contractIn = sqrt((1.0 + aInd) / (1.0 + aInd * (1.0 + tanh(1.6 * xr / R))));
      float rTubeIn = R * contractIn;
      if (rIn > rTubeIn * 1.28) continue;

      float sIn = -xr / inflowLen; // 0 at prop disk, 1 far upstream
      float fadeIn = (1.0 - smoothstep(0.35, 1.0, sIn)) * smoothstep(0.0, 0.025, -xr);
      float thetaIn = atan(yzIn.y, yzIn.x);

      // 8 delicate laminar stream-filaments arranged on outer (0.94 R) and inner (0.52 R) rings
      float nFil = 8.0;
      float dAng = abs(atan(sin(nFil * thetaIn), cos(nFil * thetaIn))) / nFil;
      float dArcOut = rTubeIn * 0.94 * dAng;
      float dOut = length(vec2(rIn - rTubeIn * 0.94, dArcOut));
      float dArcMid = rTubeIn * 0.54 * dAng;
      float dMid = length(vec2(rIn - rTubeIn * 0.54, dArcMid));

      float rFil = R * (0.042 + 0.028 * sIn);
      float filOut = exp(-0.5 * (dOut * dOut) / (rFil * rFil));
      float filMid = exp(-0.5 * (dMid * dMid) / (rFil * rFil)) * 0.72;
      // Smooth traveling advection pulses accelerating into the propeller disk
      float pulse = 0.58 + 0.42 * sin(kHelix * 0.85 * xr - spinAng * 0.85 + 2.0 * thetaIn);
      float tubeVeil = (1.0 - smoothstep(rTubeIn * 0.75, rTubeIn * 1.06, rIn)) * 0.14;

      float densIn = fadeIn * (0.72 * max(filOut, filMid) * pulse + tubeVeil);
      if (densIn < 0.01) continue;

      vec3 inCol = mix(vec3(0.14, 0.58, 0.76), vec3(0.56, 0.88, 0.96), clamp(max(filOut, filMid), 0.0, 1.0));
      float sigmaIn = densIn * (0.92 / max(R, 0.05));
      float alphaIn = 1.0 - exp(-sigmaIn * dtP);
      pwAccum += pwTrans * alphaIn * inCol;
      pwTrans *= (1.0 - alphaIn);
      continue;
    }

    // --- Downstream propwash (xr >= 0), deflected & split past the rudder ---
    float dxPast = max(xr - xRudRel, 0.0);
    float pastMix = hasRudder ? smoothstep(0.0, 0.14, dxPast) : 0.0;
    float yDefl = hasRudder ? (deflSlope * pastMix * dxPast) : 0.0;

    vec2 yzRaw = pp.yz - uPropOrigin.yz;
    vec2 yz = vec2(yzRaw.x - yDefl, yzRaw.y);
    float r = length(yz);
    float sWake = xr / wakeLen;
    float contract = sqrt((1.0 + aInd) / (1.0 + aInd * (1.0 + tanh(1.6 * xr / R))));
    float rTube = R * contract + (0.055 + 0.045 * pastMix) * xr;
    if (r > rTube * 1.75) continue;

    float fadeX = smoothstep(0.0, 0.030, xr) * (1.0 - smoothstep(0.58, 1.0, sWake));
    float thetaP = atan(yz.y, yz.x);

    // Opposite lateral shear between upper & lower halves when the slipstream splits across the rudder
    float rudderPhaseShear = hasRudder ? (0.42 * pastMix * sign(yz.y + 1e-4) * clamp(dxPast / 0.35, 0.0, 1.0)) : 0.0;

    // 5 helical tip-vortex cavitation / aerated bubble filaments locked to spinning blade tips
    float phTip = blades * (thetaP + spinAng - kHelix * xr - tipPhase + rudderPhaseShear);
    float dAng = abs(atan(sin(phTip), cos(phTip))) / blades;
    float dRad = r - rTube * 0.96;
    float dArc = rTube * 0.96 * dAng;
    float dTip = length(vec2(dRad, dArc));
    float rCore = R * (0.056 + (0.12 + 0.06 * pastMix) * sWake);
    float tipVortex = exp(-0.5 * (dTip * dTip) / (rCore * rCore)) * (1.0 - (0.50 + 0.16 * pastMix) * sWake);

    // Central hub-vortex filament (breaks up as it impinges on the rudder leading edge)
    float hubWY = 0.045 * R * sWake * cos(kHelix * xr - spinAng);
    float hubWZ = 0.045 * R * sWake * sin(kHelix * xr - spinAng);
    float dHub = length(yz - vec2(hubWY, hubWZ));
    float rHub = R * (0.052 + 0.08 * sWake);
    float hubAtten = hasRudder ? (1.0 - 0.72 * smoothstep(-0.02, 0.10, xr - (xRudRel - 0.25 * cRud))) : 1.0;
    float hubVortex = smoothstep(0.030, 0.070, xr) * exp(-0.5 * (dHub * dHub) / (rHub * rHub)) * (1.0 - 0.45 * sWake) * hubAtten;

    // Shed top & bottom rudder tip vortices streaming aft from the deflected trailing edge
    float rudTipVortex = 0.0;
    if (hasRudder) {
      float xTeRel = xRudRel + 0.70 * cRud * cos(helm);
      float yTe = uRudderZ.w + 0.70 * cRud * sin(helm);
      float dxTe = xr - xTeRel;
      if (dxTe > -0.02) {
        float yTipCenter = yTe + deflSlope * max(dxTe, 0.0) * smoothstep(0.0, 0.10, max(dxTe, 0.0));
        float rRudCore = R * (0.048 + 0.095 * clamp(dxTe / wakeLen, 0.0, 1.0));
        float dBot = length(vec2(pp.y - yTipCenter, pp.z - (uRudderZ.x + 0.015)));
        float dTop = length(vec2(pp.y - yTipCenter, pp.z - (uRudderZ.y - 0.015)));
        float dRT = min(dBot, dTop);
        float envRT = smoothstep(-0.01, 0.04, dxTe) * (1.0 - smoothstep(0.55, 1.0, sWake));
        float helmBoost = clamp(abs(helm) / 0.20, 0.0, 1.2);
        rudTipVortex = exp(-0.5 * (dRT * dRT) / (rRudCore * rRudCore)) * envRT * helmBoost;
      }
    }

    // Swirling aerated turbulent slipstream jet (slightly intensified in deflected rudder wake)
    float jetMask = 1.0 - smoothstep(rTube * 0.55, rTube * 1.18, r);
    float swirl1 = 0.5 + 0.5 * sin(blades * (thetaP + spinAng - kHelix * xr) + 8.5 * r / R);
    float swirl2 = 0.5 + 0.5 * cos(3.0 * (thetaP - 0.7 * spinAng - 1.35 * kHelix * xr) - 11.0 * r / R);
    float eddy = 0.42 + 0.58 * (0.6 * swirl1 + 0.4 * swirl2);
    float jetDens = jetMask * eddy * (0.45 + 0.55 * (1.0 - sWake)) * (0.35 + 0.65 * smoothstep(0.0, 0.10, xr)) * (1.0 + 0.22 * pastMix);

    float dens = fadeX * (3.6 * tipVortex + 2.4 * hubVortex + 3.5 * rudTipVortex + 0.50 * jetDens);
    if (dens < 0.01) continue;

    float coreMix = clamp(tipVortex * 1.15 + hubVortex * 0.95 + rudTipVortex * 1.10, 0.0, 1.0);
    vec3 approxN = v3Norm(vec3(0.18, yz.x, yz.y) + vec3(0.0, 0.0, 0.04));
    float sunLit = 0.70 + 0.30 * clamp(dot(approxN, lKey), 0.0, 1.0);
    vec3 jetCol = vec3(0.16, 0.62, 0.76) * sunLit;
    vec3 coreCol = vec3(0.88, 0.97, 1.00) * (0.84 + 0.16 * sunLit);
    vec3 sCol = mix(jetCol, coreCol, coreMix);

    float sigma = dens * (1.75 / max(R, 0.05));
    float alpha = 1.0 - exp(-sigma * dtP);
    pwAccum += pwTrans * alpha * sCol;
    pwTrans *= (1.0 - alpha);
  }
  return pwAccum + pwTrans * colIn;
}

// ============================================================================
// 3D Hydrofoil Tip-Vortex Ribbons (advected from recorded 6-DOF pose history)
// ============================================================================

vec3 compositeVortexRibbons(
  vec3 colIn,
  vec3 ro,
  vec3 rd,
  float tLimit,
  vec3 lKey,
  vec2 fragCoord
) {
  int rCount = int(uRibbonParams.x + 0.5);
  int segCount = int(uRibbonParams.y + 0.5);
  float baseCore = uRibbonParams.z;
  float intensity = uRibbonParams.w;
  if (rCount <= 0 || segCount < 2 || baseCore <= 0.0 || intensity <= 0.0 || uMode != 0) return colIn;

  vec2 span = rayBoxHit(ro, rd, uRibbonBoxMin, uRibbonBoxMax);
  float t0 = max(span.x, 0.0);
  float t1 = min(span.y, tLimit);
  if (t1 <= t0) return colIn;

  // Fetch ribbon start/end X once per pixel (8 fetches) for O(1) segment lookup along the ray
  float xStart[4];
  float invSpanX[4];
  for (int r = 0; r < 4; r++) {
    if (r < rCount) {
      float xs = texelFetch(uRibbonTex, ivec2(0, r), 0).x;
      float xe = texelFetch(uRibbonTex, ivec2(segCount - 1, r), 0).x;
      xStart[r] = xs;
      invSpanX[r] = 1.0 / max(xe - xs, 1e-4);
    } else {
      xStart[r] = 0.0;
      invSpanX[r] = 1.0;
    }
  }

  const int RB_STEPS = 72;
  float dt = (t1 - t0) / float(RB_STEPS);
  float jit = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
  float tFlow = uWakeExtra.x;
  float speed = max(uWakeParams.x, 1.0);
  float maxSegF = float(segCount - 1);

  vec3 accum = vec3(0.0);
  float trans = 1.0;

  for (int i = 0; i < RB_STEPS; i++) {
    if (trans < 0.03) break;
    float t = t0 + (float(i) + jit) * dt;
    vec3 p = ro + rd * t;
    if (uShowWater != 0 && p.z > 0.015) continue;

    float bestCore = 0.0;
    float bestHalo = 0.0;
    vec3 bestN = vec3(0.0, 0.0, 1.0);

    for (int r = 0; r < 4; r++) {
      if (r >= rCount) break;
      float uS = (p.x - xStart[r]) * invSpanX[r];
      if (uS < -0.02 || uS > 1.02) continue;

      float uClamped = clamp(uS, 0.0, 1.0);
      float fIdx = uClamped * maxSegF;
      int i0 = clamp(int(floor(fIdx)), 0, segCount - 2);
      vec4 a = texelFetch(uRibbonTex, ivec2(i0, r), 0);
      vec4 b = texelFetch(uRibbonTex, ivec2(i0 + 1, r), 0);

      vec3 ab = b.xyz - a.xyz;
      float ab2 = max(dot(ab, ab), 1e-8);
      float h = clamp(dot(p - a.xyz, ab) / ab2, 0.0, 1.0);
      vec3 cPt = a.xyz + ab * h;
      vec3 rel = p - cPt;
      float d2 = dot(rel, rel);

      float rCore = baseCore * (0.78 + 1.55 * uClamped);
      if (d2 > rCore * rCore * 14.0) continue;

      float str = mix(a.w, b.w, h);
      float env = smoothstep(0.0, 0.022, uClamped) * (1.0 - smoothstep(0.55, 1.0, uClamped));
      float d = sqrt(d2);

      // Swirling helical cavitation filaments around the trailing tip vortex core
      float theta = atan(rel.z, rel.y);
      float swirlSign = ((r & 1) == 0) ? 1.0 : -1.0;
      float ph = swirlSign * theta + 11.0 * (p.x - speed * 0.92 * tFlow) + float(r) * 1.4;
      float braid = 0.68 + 0.32 * sin(2.0 * ph);

      float core = exp(-0.5 * d2 / (rCore * rCore)) * env * str;
      float rHalo = rCore * 2.05;
      float halo = exp(-0.5 * d2 / (rHalo * rHalo)) * braid * env * str * (0.42 + 0.38 * (1.0 - uClamped));

      if (core + halo > bestCore + bestHalo) {
        bestCore = core;
        bestHalo = halo;
        bestN = (d > 1e-4) ? (rel / d) : vec3(0.0, 0.0, 1.0);
      }
    }

    float dens = intensity * (2.90 * bestCore + 0.78 * bestHalo);
    if (dens < 0.015) continue;

    float sunLit = 0.74 + 0.26 * clamp(dot(bestN, lKey), 0.0, 1.0);
    float coreMix = clamp(bestCore * 1.45, 0.0, 1.0);
    vec3 haloCol = vec3(0.14, 0.66, 0.84) * sunLit;
    vec3 coreCol = vec3(0.94, 0.99, 1.00) * (0.86 + 0.14 * sunLit);
    vec3 sCol = mix(haloCol, coreCol, coreMix);

    float sigma = dens * (0.88 / max(baseCore, 0.012));
    float alpha = 1.0 - exp(-sigma * dt);
    accum += trans * alpha * sCol;
    trans *= (1.0 - alpha);
  }
  return accum + trans * colIn;
}

// ============================================================================
// 3D CFD Scalar Wake Volume Raymarching (real k-omega SST nu_t & |omega|)
// ============================================================================

float fetchVolSample(int ix, int iy, int iz) {
  ivec2 uv = ivec2(iy * uVolDims.z + iz, ix);
  float a = texelFetch(uVolTexA, uv, 0).r;
  if (uVolBlend <= 1e-4) return a;
  float b = texelFetch(uVolTexB, uv, 0).r;
  return mix(a, b, uVolBlend);
}

float sampleVolume3D(vec3 p) {
  vec3 u = (p - uVolOrigin) / max(uVolSpacing, vec3(1e-5));
  vec3 maxU = vec3(uVolDims - 1);
  if (any(lessThan(u, vec3(0.0))) || any(greaterThan(u, maxU))) return 0.0;

  ivec3 i0 = clamp(ivec3(floor(u)), ivec3(0), uVolDims - 2);
  vec3 f = clamp(u - vec3(i0), 0.0, 1.0);

  float c000 = fetchVolSample(i0.x,     i0.y,     i0.z);
  float c100 = fetchVolSample(i0.x + 1, i0.y,     i0.z);
  float c010 = fetchVolSample(i0.x,     i0.y + 1, i0.z);
  float c110 = fetchVolSample(i0.x + 1, i0.y + 1, i0.z);
  float c001 = fetchVolSample(i0.x,     i0.y,     i0.z + 1);
  float c101 = fetchVolSample(i0.x + 1, i0.y,     i0.z + 1);
  float c011 = fetchVolSample(i0.x,     i0.y + 1, i0.z + 1);
  float c111 = fetchVolSample(i0.x + 1, i0.y + 1, i0.z + 1);

  float c00 = mix(c000, c100, f.x);
  float c10 = mix(c010, c110, f.x);
  float c01 = mix(c001, c101, f.x);
  float c11 = mix(c011, c111, f.x);
  return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

vec3 compositeScalarVolume(
  vec3 colIn,
  vec3 ro,
  vec3 rd,
  float tLimit,
  vec3 lKey,
  vec2 fragCoord
) {
  if (uVolActive == 0 || uMode != 0) return colIn;

  vec3 bLo = uVolOrigin;
  vec3 bHi = uVolOrigin + vec3(uVolDims - 1) * uVolSpacing;
  vec2 span = rayBoxHit(ro, rd, bLo, bHi);
  float t0 = max(span.x, 0.0);
  float t1 = min(span.y, tLimit);
  if (t1 <= t0) return colIn;

  const int VOL_STEPS = 48;
  float dt = (t1 - t0) / float(VOL_STEPS);
  float jit = fract(52.9829189 * fract(dot(fragCoord, vec2(0.06711056, 0.00583715))));
  float densScale = max(uVolParams.x, 0.1);
  float thresh = clamp(uVolParams.y, 0.01, 0.8);
  float invRange = 1.0 / max(1.0 - thresh, 0.05);

  vec3 accum = vec3(0.0);
  float trans = 1.0;

  for (int i = 0; i < VOL_STEPS; i++) {
    if (trans < 0.04) break;
    float t = t0 + (float(i) + jit) * dt;
    vec3 p = ro + rd * t;
    if (uShowWater != 0 && p.z > max(0.14, 0.05 * uSceneScale)) continue;

    float val = sampleVolume3D(p);
    if (val <= thresh) continue;

    float v = clamp((val - thresh) * invRange, 0.0, 1.0);
    float dens = pow(v, 1.30) * densScale;

    // 1-tap directional shading along key light for 3D volumetric depth cues
    float valL = sampleVolume3D(p + lKey * 0.16);
    float lit = clamp(0.76 + 0.55 * (val - valL), 0.52, 1.24);

    // Scientific turbulent-wake palette: deep sea-cyan outer shear -> bright aqua -> warm amber-gold core
    vec3 cLo = vec3(0.04, 0.44, 0.68);
    vec3 cMid = vec3(0.18, 0.80, 0.80);
    vec3 cHi = vec3(0.98, 0.80, 0.36);
    vec3 sCol = (v < 0.58)
      ? mix(cLo, cMid, v / 0.58)
      : mix(cMid, cHi, (v - 0.58) / 0.42);
    sCol *= lit;

    float alpha = 1.0 - exp(-dens * dt);
    accum += trans * alpha * sCol;
    trans *= (1.0 - alpha);
  }
  return accum + trans * colIn;
}

// ============================================================================
// Distant Coastal Shoreline (2-layer parallax hills + headland daymarks)
// ============================================================================

float coastalHeightNear(float xEarth, float hScale) {
  float h1 = 0.50 + 0.50 * sin(xEarth * 0.055 + 0.4);
  float h2 = 0.50 + 0.50 * sin(xEarth * 0.118 - 1.3);
  float h3 = 0.50 + 0.50 * sin(xEarth * 0.275 + 2.1);
  float treeBump = 0.50 + 0.50 * sin(xEarth * 1.45) * cos(xEarth * 0.88 + 0.7);
  // Headlands & coves dipping gently near sea level
  float profile = (0.14 + 0.58 * h1 * (0.45 + 0.55 * h2) + 0.20 * h3 + 0.055 * treeBump);
  return max(0.25, profile * hScale);
}

float coastalHeightFar(float xEarth, float hScale) {
  float h1 = 0.50 + 0.50 * sin(xEarth * 0.031 - 0.9);
  float h2 = 0.50 + 0.50 * sin(xEarth * 0.074 + 1.8);
  float h3 = 0.50 + 0.50 * sin(xEarth * 0.165 - 0.5);
  return max(0.8, (0.35 + 0.95 * h1 + 0.52 * h2 + 0.18 * h3) * hScale);
}

// Evaluates distant coastal shoreline along both sides of the channel (+Y starboard, -Y port).
// Returns true if the ray hits land before tLimit; outputs blended linear HDR color and distance.
bool evalDistantShoreline(
  vec3 ro,
  vec3 rd,
  float tLimit,
  vec3 lSun,
  float sceneScale,
  out vec3 outCol,
  out float outT
) {
  outCol = vec3(0.0);
  outT = 1e9;
  if (uEnvParams.x < 0.5 || uShowWater == 0 || uMode != 0) return false;

  // Rotate view ray into Earth-aligned horizon frame so coastline & lighthouses swing as craft turns
  float cH = uEnvPose.x;
  float sH = uEnvPose.y;
  vec3 roE = vec3(ro.x * cH - ro.y * sH, ro.x * sH + ro.y * cH, ro.z);
  vec3 rdE = vec3(rd.x * cH - rd.y * sH, rd.x * sH + rd.y * cH, rd.z);
  if (abs(rdE.y) < 0.015) return false;

  float shipX = uEnvPose.z;
  float shoreDist = max(uEnvStyle.z, 25.0);
  float shoreH = max(uEnvStyle.w, 4.0);
  float side = (rdE.y > 0.0) ? 1.0 : -1.0;
  // Closer starboard coast (in default camera view), slightly more distant port shore across the bay
  float yNear = side * ((side > 0.0) ? shoreDist : shoreDist * 1.45);
  float yFar  = side * ((side > 0.0) ? shoreDist * 1.95 : shoreDist * 2.55);

  vec3 horCol = oceanSkyColor(vec3(rd.x, rd.y, 0.004), lSun);
  float fogScale = max(36.0 * sceneScale, 65.0);

  // Layer 1: Near coastal bluffs + rocky shoreline + periodic white headland daymark tower
  float t1 = (yNear - roE.y) / rdE.y;
  if (t1 > 2.0 && t1 < tLimit) {
    float z1 = roE.z + rdE.z * t1;
    if (z1 >= -0.05) {
      float xW = roE.x + rdE.x * t1;
      float xEarth = xW + shipX + ((side < 0.0) ? 41.0 : 0.0);
      float freqScale = 75.0 / max(shoreDist, 25.0);
      float xShape = xEarth * freqScale;
      float hNear = coastalHeightNear(xShape, shoreH);
      float hDx = (coastalHeightNear(xShape + 0.8, shoreH) - coastalHeightNear(xShape - 0.8, shoreH)) / 1.6;

      // Occasional slender white coastal lighthouse / daymark tower along the coast
      float lmPeriod = max(195.0, 2.8 * shoreDist);
      float lmPhase = mod(xEarth + 0.22 * lmPeriod, lmPeriod) - 0.5 * lmPeriod;
      float lmBaseH = coastalHeightNear((xEarth - lmPhase) * freqScale, shoreH);
      float towerH = 0.36 * shoreH;
      float towerR = max(0.32, 0.052 * shoreH);
      bool onTower = abs(lmPhase) < towerR * (1.0 - 0.30 * clamp((z1 - lmBaseH) / max(towerH, 1.0), 0.0, 1.0))
        && z1 >= lmBaseH - 0.3 && z1 <= lmBaseH + towerH;

      if (onTower) {
        float uH = clamp((z1 - lmBaseH) / max(towerH, 1.0), 0.0, 1.0);
        float uX = clamp(lmPhase / max(towerR, 0.1), -1.0, 1.0);
        vec3 tNorm = v3Norm(vec3(uX * 0.7, -side * sqrt(max(1.0 - 0.49 * uX * uX, 0.05)), 0.12));
        float ndl = max(dot(tNorm, lSun), 0.0);
        bool redCap = uH > 0.76 || (uH > 0.36 && uH < 0.52);
        vec3 alb = redCap ? vec3(0.74, 0.14, 0.10) : vec3(0.92, 0.93, 0.91);
        vec3 lit = alb * (0.36 + 0.78 * ndl);
        float haze = 1.0 - exp(-t1 / (fogScale * 1.45));
        outCol = mix(lit, horCol, clamp(haze * 0.72, 0.0, 0.88));
        outT = t1;
        return true;
      }

      if (z1 <= hNear) {
        // Approximate bluff surface normal from longitudinal slope & facing the channel
        float nRidge = clamp(0.45 + 0.35 * sin(xEarth * 0.42 + z1 * 0.35), 0.15, 0.85);
        vec3 nLand = v3Norm(vec3(-hDx * 0.65, -side * 0.72, 0.45 + 0.35 * nRidge));
        float ndl = max(dot(nLand, lSun), 0.0);

        float beachMask = 1.0 - smoothstep01((z1 - 0.12 * shoreH) / (0.14 * shoreH));
        float rockBand = smoothstep01((abs(hDx) - 0.18) / 0.28) * (1.0 - beachMask);
        float treeTex = 0.5 + 0.5 * sin(xEarth * 1.9 + z1 * 1.2) * cos(xEarth * 0.75 - z1 * 0.8);

        vec3 sandCol = vec3(0.48, 0.45, 0.37);
        vec3 rockCol = vec3(0.28, 0.30, 0.32);
        vec3 pineCol = mix(vec3(0.11, 0.20, 0.14), vec3(0.19, 0.28, 0.18), treeTex);
        vec3 alb = mix(mix(pineCol, rockCol, rockBand * 0.72), sandCol, beachMask * 0.85);
        vec3 lit = alb * (0.34 * vec3(0.68, 0.78, 0.92) + vec3(1.05, 0.98, 0.86) * (0.72 * ndl));

        // Soft shoreline foam kiss right at z = 0
        float surfKiss = 1.0 - smoothstep01(z1 / (0.045 * shoreH));
        lit = mix(lit, vec3(0.78, 0.85, 0.90), surfKiss * 0.45);

        float haze = 1.0 - exp(-t1 / (fogScale * 1.45));
        // Subtle vertical mist near water level
        float lowMist = (1.0 - smoothstep01(z1 / (0.35 * shoreH))) * 0.16;
        outCol = mix(lit, horCol, clamp(haze * 0.74 + lowMist, 0.0, 0.90));
        outT = t1;
        return true;
      }
    }
  }

  // Layer 2: Higher misty coastal hills behind the near bluffs for deep parallax
  float t2 = (yFar - roE.y) / rdE.y;
  if (t2 > 2.0 && t2 < tLimit) {
    float z2 = roE.z + rdE.z * t2;
    if (z2 >= -0.05) {
      float xW2 = roE.x + rdE.x * t2;
      float xEarth2 = xW2 + shipX + ((side < 0.0) ? -29.0 : 17.0);
      float freqScale2 = 75.0 / max(shoreDist, 25.0);
      float xShape2 = xEarth2 * freqScale2;
      float hFar = coastalHeightFar(xShape2, shoreH);
      if (z2 <= hFar) {
        float hDx2 = (coastalHeightFar(xShape2 + 1.5, shoreH) - coastalHeightFar(xShape2 - 1.5, shoreH)) / 3.0;
        vec3 nFar = v3Norm(vec3(-hDx2 * 0.6, -side * 0.75, 0.55));
        float ndl2 = max(dot(nFar, lSun), 0.0);
        vec3 hillCol = vec3(0.14, 0.22, 0.26) * (0.45 + 0.65 * ndl2);
        float haze2 = 1.0 - exp(-t2 / (fogScale * 1.25));
        outCol = mix(hillCol, horCol, clamp(0.42 + haze2 * 0.50, 0.42, 0.94));
        outT = t2;
        return true;
      }
    }
  }
  return false;
}

// ============================================================================
// Floating Maritime Channel Buoys (analytic 3D SDF riding the live waves)
// ============================================================================

float sdCappedCylZ(vec3 p, float r, float halfH) {
  vec2 d = abs(vec2(length(p.xy), p.z)) - vec2(r, halfH);
  return min(max(d.x, d.y), 0.0) + length(max(d, 0.0));
}

float sdTaperedCylZ(vec3 p, float rBot, float rTop, float z0, float z1) {
  float h = max(z1 - z0, 1e-4);
  float u = clamp((p.z - z0) / h, 0.0, 1.0);
  float rAt = mix(rBot, rTop, u);
  float dr = length(p.xy) - rAt;
  float dz = max(z0 - p.z, p.z - z1);
  vec2 w = vec2(dr, dz);
  return min(max(w.x, w.y), 0.0) + length(max(w, 0.0));
}

float evalBuoySdf(vec3 q, float R, bool isStarboard, out int matId) {
  // 1) Main cylindrical float body with beveled top/bottom shoulder (z in [-0.75R, +1.05R])
  float dFloat = sdCappedCylZ(q - vec3(0.0, 0.0, 0.15 * R), R * 0.92, 0.82 * R) - 0.08 * R;
  // 2) Tapered upper spar / daymark mast (z in [+0.90R, +3.05R])
  float dMast = sdTaperedCylZ(q, 0.42 * R, 0.16 * R, 0.90 * R, 3.05 * R);
  // 3) Topmark: port = red can cylinder, starboard = green conical nun/sphere beacon
  float dTop = isStarboard
    ? (length(q - vec3(0.0, 0.0, 3.22 * R)) - 0.30 * R)
    : (sdCappedCylZ(q - vec3(0.0, 0.0, 3.25 * R), 0.28 * R, 0.26 * R) - 0.03 * R);
  // 4) Submerged ballast skirt + slender mooring line
  float dBallast = sdTaperedCylZ(q, 0.18 * R, 0.62 * R, -2.15 * R, -0.65 * R);
  float dChain = sdCappedCylZ(q - vec3(0.0, 0.0, -3.10 * R), 0.075 * R, 1.05 * R);
  float dSub = min(dBallast, dChain);

  float dUpper = min(dFloat, dMast);
  float d = min(min(dUpper, dTop), dSub);

  if (d == dTop) {
    matId = (q.z > 3.36 * R) ? 3 : 0;
  } else if (d == dSub && q.z < -0.72 * R) {
    matId = 2;
  } else {
    // Crisp white retroreflective bands on main float collar and upper spar
    bool whiteBand = (q.z > 0.22 * R && q.z < 0.56 * R) || (q.z > 1.95 * R && q.z < 2.38 * R);
    matId = whiteBand ? 1 : 0;
  }
  return d;
}

vec3 evalBuoyNormal(vec3 q, float R, bool isStarboard) {
  float e = max(0.012 * R, 1e-4);
  int mDummy;
  vec2 k = vec2(1.0, -1.0);
  return v3Norm(
    k.xyy * evalBuoySdf(q + k.xyy * e, R, isStarboard, mDummy) +
    k.yyx * evalBuoySdf(q + k.yyx * e, R, isStarboard, mDummy) +
    k.yxy * evalBuoySdf(q + k.yxy * e, R, isStarboard, mDummy) +
    k.xxx * evalBuoySdf(q + k.xxx * e, R, isStarboard, mDummy)
  );
}

// Lightweight waterline contact foam collar around the nearest channel buoy
float evalBuoyWaterFoam(vec3 wp) {
  if (uEnvParams.x < 0.5 || uShowWater == 0) return 0.0;
  float yLane = max(uEnvParams.w, 1.5);
  float R = max(uEnvStyle.y, 0.07);
  float dy = abs(abs(wp.y) - yLane);
  if (dy > 1.85 * R) return 0.0;
  float spacing = max(uEnvStyle.x, 2.0);
  float speed = uEnvParams.y;
  float tSim = uEnvParams.z;
  float xOff = (wp.y >= 0.0) ? (0.5 * spacing) : 0.0;
  float k = floor((wp.x - xOff - speed * tSim) / spacing + 0.5);
  float bx = k * spacing + xOff + speed * tSim;
  float r = length(vec2(wp.x - bx, dy));
  float ring = 1.0 - smoothstep(0.95 * R, 1.65 * R, r);
  float n = waterFoamNoise(wp * 2.4 + vec3(-speed * tSim * 0.6, 0.0, 0.0), max(uSceneScale * 0.5, 0.6));
  return ring * (0.28 + 0.72 * n) * 0.52;
}

bool traceChannelBuoys(
  vec3 ro,
  vec3 rd,
  float tLimit,
  bool hasWaveField,
  vec3 lKey,
  vec3 lFill,
  vec3 lRim,
  out float outT,
  out vec3 outCol
) {
  outT = tLimit;
  outCol = vec3(0.0);
  if (uEnvParams.x < 0.5 || uShowWater == 0 || uMode != 0) return false;

  float speed = uEnvParams.y;
  float tSim = uEnvParams.z;
  float yLane = max(uEnvParams.w, 1.5);
  float spacing = max(uEnvStyle.x, 2.0);
  float R = max(uEnvStyle.y, 0.08);
  float radBound = 4.35 * R;
  float maxBuoyT = min(tLimit, max(90.0, 26.0 * yLane));
  float cH = uEnvPose.x;
  float sH = uEnvPose.y;
  float shipX = uEnvPose.z;
  float shipY = uEnvPose.w;
  bool turningMode = abs(sH) > 1e-4 || abs(shipY) > 1e-4;
  // Ray in Earth frame (xE, yE) for Earth-anchored sea buoys when craft turns
  vec3 roE = vec3(shipX + ro.x * cH - ro.y * sH, shipY + ro.x * sH + ro.y * cH, ro.z);
  vec3 rdE = vec3(rd.x * cH - rd.y * sH, rd.x * sH + rd.y * cH, rd.z);
  float laneStep = 2.0 * yLane;
  float baseLaneIdx = turningMode ? floor((shipY - yLane) / laneStep + 0.5) : 0.0;
  int nLanes = turningMode ? 3 : 2;

  bool hitAny = false;

  for (int lane = 0; lane < 3; lane++) {
    if (lane >= nLanes) break;
    float byE = turningMode ? ((baseLaneIdx + float(lane - 1)) * laneStep + yLane) : ((lane == 1) ? yLane : -yLane);
    bool isStbd = turningMode ? (mod(abs(baseLaneIdx + float(lane - 1)), 2.0) < 0.5) : (lane == 1);
    float xOff = isStbd ? (0.5 * spacing) : 0.0;

    float xCenterE;
    if (abs(rdE.y) > 0.025) {
      float tCross = (byE - roE.y) / rdE.y;
      if (tCross < -radBound || tCross > maxBuoyT + radBound) continue;
      xCenterE = roE.x + rdE.x * max(tCross, 0.0);
    } else {
      if (abs(roE.y - byE) > radBound) continue;
      xCenterE = roE.x + rdE.x * 8.0;
    }

    float k0 = floor((xCenterE - xOff) / spacing + 0.5);
    for (int dk = -2; dk <= 2; dk++) {
      float k = k0 + float(dk);
      float bxE = k * spacing + xOff;
      // Map Earth-anchored buoy (bxE, byE) into current boat-frame (bx, by)
      float dxE = bxE - shipX;
      float dyE = byE - shipY;
      float bx =  cH * dxE + sH * dyE;
      float by = -sH * dxE + cH * dyE;
      float etaB = hasWaveField ? sampleWaveEta(bx, by) : 0.0;
      float bob = 0.07 * R * sin(2.4 * tSim + k * 2.13 + float(lane) * 1.7);
      vec3 bOrg = vec3(bx, by, etaB + bob);
      vec3 bSphereCtr = bOrg + vec3(0.0, 0.0, 0.10 * R);

      vec3 oc = ro - bSphereCtr;
      float bDot = dot(oc, rd);
      float cDot = dot(oc, oc) - radBound * radBound;
      float disc = bDot * bDot - cDot;
      if (disc < 0.0) continue;

      float sq = sqrt(disc);
      float t0 = max(-bDot - sq, 0.002);
      float t1 = min(-bDot + sq, outT);
      if (t1 <= t0) continue;

      // Tilt buoy gently with local wave normal (damped for realistic metacentric righting)
      vec3 nW = hasWaveField ? sampleWaveNormalC1(bx, by) : vec3(0.0, 0.0, 1.0);
      vec3 upB = v3Norm(mix(vec3(0.0, 0.0, 1.0), nW, 0.55));
      vec3 rightB = v3Norm(cross(vec3(1.0, 0.0, 0.0), upB));
      vec3 fwdB = cross(upB, rightB);

      float tb = t0;
      int matHit = 0;
      bool bHit = false;
      for (int st = 0; st < 28; st++) {
        if (tb > t1) break;
        vec3 pw = ro + rd * tb;
        vec3 dW = pw - bOrg;
        vec3 q = vec3(dot(dW, fwdB), dot(dW, rightB), dot(dW, upB));
        float d = evalBuoySdf(q, R, isStbd, matHit);
        if (d < 0.004 * R) {
          bHit = true;
          break;
        }
        tb += d * 0.90;
      }

      if (bHit && tb < outT) {
        vec3 pw = ro + rd * tb;
        vec3 dW = pw - bOrg;
        vec3 q = vec3(dot(dW, fwdB), dot(dW, rightB), dot(dW, upB));
        vec3 nLoc = evalBuoyNormal(q, R, isStbd);
        vec3 nWorld = v3Norm(fwdB * nLoc.x + rightB * nLoc.y + upB * nLoc.z);

        vec3 alb;
        if (matHit == 1) {
          alb = vec3(0.92, 0.94, 0.95);
        } else if (matHit == 2) {
          alb = vec3(0.11, 0.16, 0.20);
        } else if (matHit == 3) {
          alb = vec3(0.98, 0.88, 0.45);
        } else {
          // IALA maritime channel colors: crisp red (port) and emerald green (starboard)
          alb = isStbd ? vec3(0.06, 0.54, 0.25) : vec3(0.80, 0.13, 0.09);
        }

        float ndlKey = max(dot(nWorld, lKey), 0.0);
        float ndlFill = max(dot(nWorld, lFill), 0.0);
        float ndlRim = max(dot(nWorld, lRim), 0.0);
        vec3 hVec = v3Norm(lKey - rd);
        float sp = pow(max(dot(nWorld, hVec), 0.0), 32.0);
        vec3 skyAmb = vec3(0.42, 0.54, 0.68) * (0.5 + 0.5 * nWorld.z)
          + vec3(0.12, 0.26, 0.34) * (0.5 - 0.5 * nWorld.z);
        vec3 lit = alb * (0.34 * skyAmb + vec3(0.82 * ndlKey + 0.22 * ndlFill))
          + vec3(1.0, 0.97, 0.92) * (0.28 * sp + 0.12 * ndlRim);
        if (matHit == 3) lit += vec3(0.35, 0.28, 0.10);

        // Distance aerial perspective matching ocean horizon fog
        float fog = 1.0 - exp(-tb / max(36.0 * uSceneScale, 65.0));
        vec3 horCol = oceanSkyColor(vec3(rd.x, rd.y, 0.004), lKey);
        outCol = mix(lit, horCol, fog * 0.78);
        outT = tb;
        hitAny = true;
      }
    }
  }
  return hitAny;
}

vec3 compositeVolumetrics(
  vec3 colIn,
  vec3 ro,
  vec3 rd,
  float tLimit,
  vec3 lKey,
  vec2 fragCoord
) {
  vec3 c = colIn;
  c = compositePropwash(c, ro, rd, tLimit, lKey, fragCoord);
  c = compositeVortexRibbons(c, ro, rd, tLimit, lKey, fragCoord);
  c = compositeScalarVolume(c, ro, rd, tLimit, lKey, fragCoord);
  return c;
}

// ============================================================================
// Single-Sample Ray Pipeline (Stages 1 -> 2 -> 3 -> 4 in linear HDR)
// ============================================================================

vec3 renderRayLinear(vec2 fragCoord, vec2 jitter) {
  float width = uResolution.x;
  float height = uResolution.y;
  float aspect = width / height;
  // Convert WebGL bottom-left gl_FragCoord to top-down pixel coordinates matching sdf_raymarch.lam
  float px = floor(fragCoord.x);
  float py = (height - 1.0) - floor(fragCoord.y);
  float ndcX = (2.0 * ((px + jitter.x) / width) - 1.0) * aspect * uTanHalfFov;
  float ndcY = (1.0 - 2.0 * ((py + jitter.y) / height)) * uTanHalfFov;

  vec3 ro = uEye;
  vec3 rd = v3Norm(uCamFwd + uCamRight * ndcX + uCamUp * ndcY);

  vec3 lStudioKey, lFill, lRim;
  studioLights(uCamFwd, uCamRight, uUpHint, lStudioKey, lFill, lRim);
  vec3 lSun = oceanSunDir(uCamFwd, uCamRight, uUpHint);
  vec3 lKey = (uShowWater != 0) ? lSun : lStudioKey;

  vec3 sliceN = v3Norm(uSliceNormal);
  vec3 sliceU, sliceV;
  sliceTangentBasis(sliceN, sliceU, sliceV);

  float sceneScale = max(uSceneScale, 0.25);
  float hFine = max(uFineSpacing.x, max(uFineSpacing.y, uFineSpacing.z));
  bool hasWaveField = (uShowWater != 0) && (uWaveActive != 0) && uWaveDims.x >= 2 && uWaveDims.y >= 2;

  // --- Stage 1: Over-relaxed sphere tracing + 4-step bisection ---
  vec2 boxSpan = rayBoxHit(ro, rd, uBoxMin, uBoxMax);
  vec2 span = (uMode == 2) ? clipRayHalfSpace(ro, rd, boxSpan.x, boxSpan.y, sliceN, uSliceOffset) : boxSpan;
  float tStart = span.x;
  float tEnd = span.y;

  bool hit = false;
  float tHit = 1e9;

  if (tEnd >= tStart) {
    float t = tStart;
    float tPrev = tStart;
    float prevSafeR = 0.0;
    float prevStep = 0.0;
    float lastPhi = 0.0;
    int bisectRem = 0;

    for (int step = 0; step < 148; step++) {
      if ((hit && bisectRem == 0) || (!hit && (t > tEnd || step >= 144))) {
        break;
      }
      float tEval = hit ? 0.5 * (tPrev + t) : t;
      vec3 p = ro + rd * tEval;
      bool useCoarseOnly = !hit && uFineBandGuard > 0.0 && lastPhi > uFineBandGuard;
      float phi = evalTwoLevelPhi(p, useCoarseOnly);

      if (hit) {
        if (phi > 0.0) {
          tPrev = tEval;
        } else {
          t = tEval;
        }
        bisectRem -= 1;
        if (bisectRem == 0) {
          t = 0.5 * (tPrev + t);
          break;
        }
      } else {
        float safeR = phi * 0.80;
        bool overshot = prevStep > 0.0 && (prevSafeR + max(safeR, 0.0)) < prevStep;
        if (overshot) {
          t = (t - prevStep) + prevSafeR;
          prevSafeR = 0.0;
          prevStep = 0.0;
          lastPhi = 0.0;
        } else {
          float pixTol = clamp(0.35 * t * uTanHalfFov / height, 1e-5 * sceneScale, 0.002 * sceneScale);
          if (phi < pixTol) {
            hit = true;
            lastPhi = phi;
            bisectRem = (phi < 0.0 && t > tPrev + 1e-6 * sceneScale) ? 4 : 0;
            if (bisectRem == 0) break;
          } else {
            float omega = (safeR > 2.5 * hFine) ? 1.30 : 1.0;
            float sStep = max(safeR * omega, 0.5 * pixTol);
            tPrev = t;
            t += sStep;
            prevSafeR = safeR;
            prevStep = sStep;
            lastPhi = phi;
          }
        }
      }
    }
    if (hit) {
      tHit = t;
    }
  }

  // --- Stage 2 & 3: Analytical C1 normal + AO + IQ soft shadows + Mode 0..5 shading ---
  float etaEye = hasWaveField ? sampleWaveEta(ro.x, ro.y) : 0.0;
  bool camUnderwater = (uShowWater != 0) && (ro.z < etaEye);
  vec3 baseCol = (uShowWater != 0)
    ? (camUnderwater ? underwaterBgColor(rd, lSun) : oceanSkyColor(rd, lSun))
    : skyColor(rd);
  float tVis = hit ? tHit : 1e9;
  bool hasOb = hit;

  if (hit) {
    vec3 hp = ro + rd * tHit;
    float hPhi, hBlockDist, hAdjVal;
    vec3 hGrad;
    bool hIsFine;
    evalTwoLevelPhiGrad(hp, hPhi, hGrad, hIsFine, hBlockDist, hAdjVal);

    float pxWorld = pixelWorldSize(tHit, uTanHalfFov, height);
    float gradNorm = sqrt(max(dot(hGrad, hGrad), 1e-24));
    float cutTol = max(2.2 * pxWorld, 0.002 * sceneScale);
    bool onCutPlane = (uMode == 2) && (abs(dot(hp, sliceN) - uSliceOffset) < cutTol) && (hPhi <= cutTol);

    if (onCutPlane) {
      baseCol = shadeSdfSliceV2(hp, hPhi, uEpsSdf, uDx, sliceU, sliceV, pxWorld, false, hIsFine, gradNorm);
    } else {
      vec3 n = v3Norm(hGrad);
      float aoDists[4] = float[4](0.008 * sceneScale, 0.022 * sceneScale, 0.050 * sceneScale, 0.110 * sceneScale);
      float aoWeights[4] = float[4](1.0, 0.72, 0.48, 0.28);
      float aoSum = 0.0;
      for (int k = 0; k < 4; k++) {
        float dProbe = aoDists[k];
        vec3 pProbe = hp + n * dProbe;
        float phiRaw = evalTwoLevelPhi(pProbe, false);
        float dEff = (uMode == 2) ? max(phiRaw, uSliceOffset - dot(pProbe, sliceN)) : phiRaw;
        aoSum += aoWeights[k] * max(dProbe - dEff, 0.0) / dProbe;
      }

      float ts = max(0.008 * sceneScale, 2.0 * hFine);
      float tMaxSh = 1.25 * sceneScale;
      float nBias = max(0.003 * sceneScale, 1.2 * hFine);
      float shMinStep = 0.0025 * sceneScale;
      float shMaxStep = 0.065 * sceneScale;
      float sh = 1.0;
      float prevD = 1e10;
      float lastShPhi = 0.0;

      for (int k = 0; k < 40; k++) {
        if (ts > tMaxSh || sh <= 0.21) break;
        vec3 pSh = hp + n * nBias + lKey * ts;
        bool useCoarseSh = uFineBandGuard > 0.0 && lastShPhi > uFineBandGuard;
        float phiRaw = evalTwoLevelPhi(pSh, useCoarseSh);
        float dEff = (uMode == 2) ? max(phiRaw, uSliceOffset - dot(pSh, sliceN)) : phiRaw;

        bool useTri = prevD < 1e9 && dEff > 0.0 && dEff <= prevD;
        float yTri = useTri ? (dEff * dEff) / max(2.0 * prevD, 1e-12) : 0.0;
        float dPerp = useTri ? sqrt(max(dEff * dEff - yTri * yTri, 0.0)) : max(dEff, 0.0);
        float tEff = max(ts - yTri, 1e-5 * sceneScale);
        float penumbra = (dEff <= 0.0) ? 0.20 : clamp(7.5 * dPerp / tEff, 0.20, 1.0);
        sh = min(sh, penumbra);
        ts += clamp(dEff * 0.80, shMinStep, shMaxStep);
        prevD = max(dEff, 1e-6 * sceneScale);
        lastShPhi = phiRaw;
      }

      float ao = clamp(1.0 - 0.18 * aoSum, 0.28, 1.0);
      // Evaluate hull paint & drafting lines in body coordinates so bootstripe moves with 6DOF pose
      vec3 bodyPaintPt = uPivot + uRotT * (hp - uCg);
      baseCol = shadeHullSurfaceV2(
        bodyPaintPt, n, rd, lKey, lFill, lRim, ao, sh,
        sceneScale, pxWorld, uMode, uShowLines != 0, uLineSpacing,
        hIsFine, gradNorm, hBlockDist, hAdjVal, uAdjScale
      );
    }
  }

  // Mode 2: Translucent exterior cutaway SDF slice plane
  if (uMode == 2) {
    float margin = 0.015 * sceneScale;
    float denom = dot(rd, sliceN);
    if (abs(denom) > 1e-5) {
      float tSl = (uSliceOffset - dot(ro, sliceN)) / denom;
      vec3 sp = ro + rd * tSl;
      float pxWorld = pixelWorldSize(max(tSl, 1e-3), uTanHalfFov, height);
      float cutTol = max(2.2 * pxWorld, 0.002 * sceneScale);
      bool inSliceBox = tSl > boxSpan.x && tSl < boxSpan.y
        && (!hit || tSl < tHit - cutTol)
        && all(greaterThanEqual(sp, uBoxMin + margin))
        && all(lessThanEqual(sp, uBoxMax - margin));
      if (inSliceBox) {
        float phiSl = evalTwoLevelPhi(sp, false);
        vec3 sc = shadeSdfSliceV2(sp, phiSl, uEpsSdf, uDx, sliceU, sliceV, pxWorld, false, true, 1.0);
        float aSl = (phiSl <= 0.004 * sceneScale) ? 1.0 : ((phiSl <= uEpsSdf * 2.5) ? 0.82 : 0.48);
        baseCol = mix(baseCol, sc, aSl);
      }
    }
  } else if (uMode == 1) {
    // Mode 1: Exact Amanatides-Woo 3D DDA cut-cell voxel shell
    float dxDda = max(uDx, 1e-4);
    vec2 clipSpan = clipRayHalfSpace(ro, rd, boxSpan.x, boxSpan.y, sliceN, uSliceOffset);
    float tS = clipSpan.x;
    float tE = hit ? min(tHit, clipSpan.y) : clipSpan.y;
    if (tE >= tS) {
      ivec3 stepI = ivec3(rd.x >= 0.0 ? 1 : -1, rd.y >= 0.0 ? 1 : -1, rd.z >= 0.0 ? 1 : -1);
      vec3 safeRd = vec3(
        abs(rd.x) > 1e-6 ? rd.x : 1e-6,
        abs(rd.y) > 1e-6 ? rd.y : 1e-6,
        abs(rd.z) > 1e-6 ? rd.z : 1e-6
      );
      vec3 invD = 1.0 / safeRd;
      vec3 tDelta = vec3(
        abs(rd.x) > 1e-6 ? dxDda * abs(invD.x) : 1e9,
        abs(rd.y) > 1e-6 ? dxDda * abs(invD.y) : 1e9,
        abs(rd.z) > 1e-6 ? dxDda * abs(invD.z) : 1e9
      );
      ivec3 ijk;
      vec3 tMax;
      ddaResetAt(ro, rd, tS, uBoxMin, dxDda, invD, ijk, tMax);
      float tCurr = tS;
      bool vFound = false;
      float chiV = 0.0;
      bool fromDda = false;
      vec3 ddaN = vec3(0.0, 0.0, 1.0);

      for (int iter = 0; iter < 256; iter++) {
        if (tCurr > tE || any(lessThan(ijk, ivec3(0))) || any(greaterThan(ijk, ivec3(2000)))) {
          break;
        }
        vec3 cCtr = uBoxMin + (vec3(ijk) + 0.5) * dxDda;
        float phiC = evalTwoLevelPhi(cCtr, false);
        float chiC = sdfSmoothstepChi(phiC, uEpsSdf);
        bool onKept = dot(cCtr, sliceN) >= uSliceOffset - 0.5 * dxDda;
        if (onKept && chiC > 0.06 && chiC < 0.94) {
          vFound = true;
          chiV = chiC;
          break;
        }
        float tNext = min(tMax.x, min(tMax.y, tMax.z));
        float tJump = tCurr + max(phiC - uEpsSdf - 1.15 * dxDda, 0.0) * 0.80;
        if (phiC > uEpsSdf + 1.85 * dxDda && tJump > tNext + 0.5 * dxDda) {
          ddaResetAt(ro, rd, tJump, uBoxMin, dxDda, invD, ijk, tMax);
          tCurr = tJump;
          fromDda = false;
        } else {
          bool isX = tMax.x <= tMax.y && tMax.x <= tMax.z;
          bool isY = !isX && tMax.y <= tMax.z;
          if (isX) {
            ijk.x += stepI.x;
            tCurr = tMax.x;
            tMax.x += tDelta.x;
            ddaN = vec3(-float(stepI.x), 0.0, 0.0);
          } else if (isY) {
            ijk.y += stepI.y;
            tCurr = tMax.y;
            tMax.y += tDelta.y;
            ddaN = vec3(0.0, -float(stepI.y), 0.0);
          } else {
            ijk.z += stepI.z;
            tCurr = tMax.z;
            tMax.z += tDelta.z;
            ddaN = vec3(0.0, 0.0, -float(stepI.z));
          }
          fromDda = true;
        }
      }

      if (vFound) {
        vec3 cOrgV = uBoxMin + vec3(ijk) * dxDda;
        float tVox = fromDda ? tCurr : rayBoxHit(ro, rd, cOrgV, cOrgV + vec3(dxDda)).x;
        if (!hit || tVox < tHit) {
          vec3 vp = ro + rd * tVox;
          vec3 nFace = fromDda ? ddaN : voxelBoxFaceNormal(vp, cOrgV, dxDda);
          float pxWorld = pixelWorldSize(tVox, uTanHalfFov, height);
          vec3 vCol = shadeVoxelCubeV2(vp, cOrgV, dxDda, nFace, lKey, lFill, chiV, pxWorld);
          baseCol = mix(baseCol, vCol, 0.90);
          tVis = tVox;
          hasOb = true;
        }
      }
    }
  }

  // Intersect floating maritime channel buoys (port red / starboard green) bobbing on live waves
  float tBuoy;
  vec3 buoyCol;
  if (traceChannelBuoys(ro, rd, hasOb ? tVis : 1e9, hasWaveField, lKey, lFill, lRim, tBuoy, buoyCol)) {
    baseCol = buoyCol;
    tVis = tBuoy;
    hasOb = true;
  }

  // Intersect stationary NACA 0015 marine spade rudder placed in the propeller slipstream
  float tRud;
  vec3 rudCol;
  if (tracePropRudder(ro, rd, hasOb ? tVis : 1e9, lKey, lFill, lRim, tRud, rudCol)) {
    baseCol = rudCol;
    tVis = tRud;
    hasOb = true;
  }

  // Above water (or water hidden): composite volumetric wake/flow FX into baseCol BEFORE Stage 4
  // so shadeWaterSurface naturally Fresnel-blends sky reflection over submerged volumetrics.
  // Underwater: composite AFTER Stage 4 so volumetrics render in front of the water underside / TIR horizon.
  if (!camUnderwater) {
    baseCol = compositeVolumetrics(baseCol, ro, rd, hasOb ? tVis : 1e9, lKey, fragCoord);
  }

  // --- Stage 4: Free-surface water (calm or time-stepped eta(x, y)) / studio floor ---
  float waveMaxEff = max(uWaveMaxAmp * uWaveAmpScale, 0.005 * sceneScale);
  float hWave = max(min(uWaveSpacing.x, uWaveSpacing.y), 0.005 * sceneScale);
  float maxWaterT = max(150.0 * sceneScale, 400.0);
  float tObj = hasOb ? tVis : 1e9;

  bool hasSurf = false;
  bool isWaterSurf = false;
  float tSurf = 1e9;
  vec3 nWave = vec3(0.0, 0.0, 1.0);

  if (uShowWater != 0) {
    isWaterSurf = true;
    float sideSign = camUnderwater ? -1.0 : 1.0;
    bool headsToSurf = camUnderwater
      ? (rd.z > 1e-5 || (hasWaveField && ro.z > -waveMaxEff))
      : (rd.z < -1e-5 || (hasWaveField && ro.z < waveMaxEff));
    if (hasWaveField) {
      vec2 slab = rayZSlabHit(ro, rd, -waveMaxEff, waveMaxEff);
      float tS0 = slab.x;
      float tS1 = min(min(slab.y, tObj), maxWaterT);
      if (headsToSurf && tS1 >= tS0) {
        float tw = tS0;
        float twPrev = tS0;
        bool wFound = false;
        for (int ws = 0; ws < 64; ws++) {
          if (tw > tS1) {
            vec3 pwEnd = ro + rd * tS1;
            if (sideSign * (pwEnd.z - sampleWaveEta(pwEnd.x, pwEnd.y)) <= 0.0) {
              tw = tS1;
              wFound = true;
            }
            break;
          }
          vec3 pw = ro + rd * tw;
          float eta = sampleWaveEta(pw.x, pw.y);
          float dz = sideSign * (pw.z - eta);
          if (dz <= 0.0) {
            wFound = true;
            break;
          }
          float stepW = clamp(dz * 0.65 / max(abs(rd.z), 0.12), 0.35 * hWave, 2.5 * hWave);
          twPrev = tw;
          tw += stepW;
        }
        if (!wFound) {
          bool calmHeading = camUnderwater ? (rd.z > 1e-5 && ro.z < 0.0) : (rd.z < -1e-5 && ro.z > 0.0);
          if (calmHeading) {
            float twCalm = -ro.z / rd.z;
            if (twCalm >= tS0 && twCalm <= tS1 && twCalm > 0.0 && twCalm < maxWaterT && twCalm < tObj) {
              hasSurf = true;
              tSurf = twCalm;
              nWave = vec3(0.0, 0.0, 1.0);
            }
          }
        } else {
          float tLo = twPrev;
          float tHi = tw;
          for (int b = 0; b < 4; b++) {
            float tMid = 0.5 * (tLo + tHi);
            vec3 pm = ro + rd * tMid;
            if (sideSign * (pm.z - sampleWaveEta(pm.x, pm.y)) > 0.0) {
              tLo = tMid;
            } else {
              tHi = tMid;
            }
          }
          float tExact = 0.5 * (tLo + tHi);
          if (tExact < tObj) {
            vec3 wp0 = ro + rd * tExact;
            hasSurf = true;
            tSurf = tExact;
            nWave = sampleWaveNormalC1(wp0.x, wp0.y);
          }
        }
      }
    } else if (camUnderwater ? (rd.z > 1e-5) : (rd.z < -1e-5)) {
      float tw = -ro.z / rd.z;
      if (tw > 0.0 && tw < maxWaterT && tw < tObj) {
        hasSurf = true;
        tSurf = tw;
        nWave = vec3(0.0, 0.0, 1.0);
      }
    }
  } else if (uShowFloor != 0 && rd.z < -1e-5) {
    float tFloor = (uFloorZ - ro.z) / rd.z;
    if (tFloor > 0.0 && tFloor < maxWaterT && tFloor < tObj) {
      hasSurf = true;
      isWaterSurf = false;
      tSurf = tFloor;
    }
  }

  vec3 finalLin = baseCol;
  if (hasSurf) {
    vec3 sp = ro + rd * tSurf;
    float phiSurf = evalCoarsePhiWorld(sp);
    float pxWorld = pixelWorldSize(tSurf, uTanHalfFov, height);
    if (isWaterSurf) {
      // Fast 36-step coarse-only planar hull reflection on wavy water surface (from above or below)
      vec3 nReflect = camUnderwater ? -nWave : nWave;
      vec3 rdRefl = v3Norm(rd - nReflect * (2.0 * dot(rd, nReflect)));
      vec3 roRefl = sp + nReflect * (0.002 * sceneScale);
      vec2 rSpan = rayBoxHit(roRefl, rdRefl, uBoxMin, uBoxMax);
      bool hasRefl = false;
      vec3 reflCol = vec3(0.0);
      float reflFade = 0.0;
      bool reflAimed = camUnderwater ? (rdRefl.z < 0.15) : (rdRefl.z > -0.15);
      if (reflAimed && rSpan.y >= rSpan.x) {
        float tr = rSpan.x;
        for (int rs = 0; rs < 36; rs++) {
          if (tr > rSpan.y) break;
          vec3 rp = roRefl + rdRefl * tr;
          float phiR = evalCoarsePhiWorld(rp);
          if (phiR < 0.0025 * sceneScale) {
            vec3 gR = evalCoarseGradWorld(rp);
            vec3 bRawR = uPivot + uRotT * (rp - uCg);
            reflCol = shadeHullReflected(bRawR, gR, lKey, sceneScale);
            reflFade = exp(-0.45 * tr / sceneScale);
            hasRefl = true;
            break;
          }
          tr += max(phiR * 0.80, 0.002 * sceneScale);
        }
      }
      if (camUnderwater) {
        finalLin = shadeWaterUnderside(
          baseCol, ro, rd, sp, nWave, lSun, tSurf, tObj, hasOb,
          phiSurf, reflCol, hasRefl, reflFade, sceneScale, pxWorld,
          hasWaveField, waveMaxEff, uShowLines != 0
        );
      } else {
        finalLin = shadeWaterSurface(
          baseCol, ro, rd, sp, nWave, lSun, tSurf, tObj, hasOb,
          phiSurf, reflCol, hasRefl, reflFade, sceneScale, pxWorld,
          hasWaveField, waveMaxEff, uShowLines != 0
        );
      }
    } else {
      finalLin = shadeStudioFloor(baseCol, sp, rd, tSurf, phiSurf, sceneScale, pxWorld);
    }
  } else if (camUnderwater && hasOb) {
    // Camera and hit hull/foil are both underwater: apply light Beer-Lambert water tint
    float uwDist = max(tObj, 0.0) / max(sceneScale, 0.5);
    vec3 tr = exp(vec3(-0.42, -0.15, -0.09) * uwDist);
    vec3 uwCol = underwaterBgColor(rd, lSun);
    finalLin = uwCol + (baseCol - uwCol) * tr;
  }

  // Distant coastal shoreline sitting geometrically at z = 0 (occluded by hull, buoys, and foreground waves)
  if (!camUnderwater && uShowWater != 0 && uMode == 0) {
    float tShoreLim = min(tObj, hasSurf ? tSurf : 1e9);
    vec3 shoreCol;
    float shoreT;
    if (evalDistantShoreline(ro, rd, tShoreLim, lSun, sceneScale, shoreCol, shoreT)) {
      finalLin = shoreCol;
    }
  }

  if (camUnderwater) {
    float tVolLimit = min(tObj, hasSurf ? tSurf : 1e9);
    finalLin = compositeVolumetrics(finalLin, ro, rd, tVolLimit, lKey, fragCoord);
  }
  return finalLin;
}

void main() {
  vec3 lin;
  if (uSsaa >= 2) {
    lin = 0.25 * (
      renderRayLinear(gl_FragCoord.xy, vec2(0.25, 0.25)) +
      renderRayLinear(gl_FragCoord.xy, vec2(0.75, 0.25)) +
      renderRayLinear(gl_FragCoord.xy, vec2(0.25, 0.75)) +
      renderRayLinear(gl_FragCoord.xy, vec2(0.75, 0.75))
    );
  } else {
    lin = renderRayLinear(gl_FragCoord.xy, vec2(0.5, 0.5));
  }
  fragColor = vec4(linearToDisplay(lin), 1.0);
}
`;
