// WebGL2 native browser raymarcher for Format-v2 two-level SDF bricks +
// time-stepped 6DOF rigid-body poses + dynamic 2D free-surface wave heightfields.
// Mirrors `crates/lam-render/src/raymarch.rs` (`SdfRaymarchRenderer` / `SdfRenderSession`).

import { VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC } from './shaders.js';
import {
  computeLocalBrickBounds,
  computeWorldBrickBounds,
  packLinearToAtlas2D,
  quatRotateVec,
  quatToRotMatricesGL,
  validateBrick,
} from './sdf_brick.js';

export const RENDER_MODES = {
  shaded: 0,
  cutcell: 1,
  cutaway: 2,
  zebra: 3,
  diag: 4,
  adjoint: 5,
};

function compileShader(gl, type, source) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || 'unknown compile error';
    gl.deleteShader(sh);
    throw new Error(`GLSL compile failed (${type === gl.VERTEX_SHADER ? 'vert' : 'frag'}):\n${log}`);
  }
  return sh;
}

function linkProgram(gl, vertSrc, fragSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'unknown link error';
    gl.deleteProgram(prog);
    throw new Error(`GLSL link failed:\n${log}`);
  }
  return prog;
}

function createNearestTexture(gl) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

function uploadR32F(gl, tex, width, height, data, realloc = true) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  if (realloc) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, width, height, 0, gl.RED, gl.FLOAT, data);
  } else {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RED, gl.FLOAT, data);
  }
}

function uploadR32I(gl, tex, width, height, data) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32I, width, height, 0, gl.RED_INTEGER, gl.INT, data);
}

function uploadR8(gl, tex, width, height, data, realloc = true) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  if (realloc) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, width, height, 0, gl.RED, gl.UNSIGNED_BYTE, data);
  } else {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RED, gl.UNSIGNED_BYTE, data);
  }
}

function uploadRGBA32F(gl, tex, width, height, data, realloc = true) {
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  if (realloc) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, data);
  } else {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.FLOAT, data);
  }
}

function v3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function v3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function v3Norm(v) {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-12 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 0];
}

function computeCameraBasis(eye, lookAt, upHint = [0, 0, 1]) {
  const fwd = v3Norm(v3Sub(lookAt, eye));
  const c0 = v3Cross(fwd, upHint);
  const c0Sq = c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2];
  const rightRaw = c0Sq > 1e-10 ? c0 : v3Cross(fwd, [0, 1, 0]);
  const right = v3Norm(rightRaw);
  const camUp = v3Cross(right, fwd);
  return { fwd, right, camUp };
}

export class WebGLSdfRaymarcher {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 is not supported in this browser/device.');
    }
    this.gl = gl;
    this.maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    this.rendererInfo = this._queryRendererInfo();
    this.contextLost = false;
    this._onContextLost = (e) => {
      e.preventDefault();
      this.contextLost = true;
    };
    canvas.addEventListener('webglcontextlost', this._onContextLost, false);

    this.program = linkProgram(gl, VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC);
    this.vao = gl.createVertexArray();

    // Cache all uniform locations once
    const uniformNames = [
      'uPoolTex', 'uSlotsTex', 'uCoarseTex', 'uDPoolTex', 'uDCoarseTex',
      'uPoolMask', 'uPoolShift', 'uPoolLen',
      'uSlotsMask', 'uSlotsShift', 'uSlotsLen',
      'uCoarseMask', 'uCoarseShift', 'uCoarseLen',
      'uHasAdjPool', 'uHasAdjCoarse',
      'uFineDims', 'uFineOrigin', 'uFineSpacing', 'uInvFineSpacing',
      'uBlockSize', 'uBlockDims',
      'uCoarseDims', 'uCoarseOrigin', 'uCoarseSpacing', 'uInvCoarseSpacing',
      'uSymAxis', 'uSymValue', 'uFineBandGuard',
      'uCg', 'uPivot', 'uRotT', 'uRot', 'uDemihullOffset',
      'uWaveTexA', 'uWaveTexB', 'uWaveBlend', 'uWaveActive',
      'uWaveDims', 'uWaveOrigin', 'uWaveSpacing', 'uWaveMaxAmp', 'uWaveAmpScale', 'uWaveSymY',
      'uResolution', 'uMode', 'uEye', 'uCamFwd', 'uCamRight', 'uCamUp', 'uUpHint',
      'uTanHalfFov', 'uBoxMin', 'uBoxMax', 'uDx', 'uEpsSdf',
      'uSliceNormal', 'uSliceOffset', 'uSceneScale',
      'uShowWater', 'uShowLines', 'uLineSpacing', 'uShowFloor', 'uFloorZ', 'uAdjScale', 'uSsaa',
      'uPropOrigin', 'uPropParams', 'uPropSpin', 'uRudderParams', 'uRudderZ',
      'uVolTexA', 'uVolTexB', 'uVolBlend', 'uVolActive',
      'uVolDims', 'uVolOrigin', 'uVolSpacing', 'uVolParams',
      'uRibbonTex', 'uRibbonParams', 'uRibbonBoxMin', 'uRibbonBoxMax',
      'uWakeParams', 'uWakeExtra', 'uStrutX',
      'uEnvParams', 'uEnvStyle', 'uEnvPose',
    ];
    this.u = {};
    for (const name of uniformNames) {
      this.u[name] = gl.getUniformLocation(this.program, name);
    }

    // Create textures & seed with valid 1x1 defaults
    this.texPool = createNearestTexture(gl);
    this.texSlots = createNearestTexture(gl);
    this.texCoarse = createNearestTexture(gl);
    this.texDPool = createNearestTexture(gl);
    this.texDCoarse = createNearestTexture(gl);
    this.texWaveA = createNearestTexture(gl);
    this.texWaveB = createNearestTexture(gl);
    this.texVolA = createNearestTexture(gl);
    this.texVolB = createNearestTexture(gl);
    this.texRibbon = createNearestTexture(gl);

    uploadR32F(gl, this.texPool, 1, 1, new Float32Array([1.0]));
    uploadR32I(gl, this.texSlots, 1, 1, new Int32Array([-1]));
    uploadR32F(gl, this.texCoarse, 1, 1, new Float32Array([1.0]));
    uploadR32F(gl, this.texDPool, 1, 1, new Float32Array([0.0]));
    uploadR32F(gl, this.texDCoarse, 1, 1, new Float32Array([0.0]));
    uploadR32F(gl, this.texWaveA, 1, 1, new Float32Array([0.0]));
    uploadR32F(gl, this.texWaveB, 1, 1, new Float32Array([0.0]));
    uploadR8(gl, this.texVolA, 1, 1, new Uint8Array([0]));
    uploadR8(gl, this.texVolB, 1, 1, new Uint8Array([0]));
    uploadRGBA32F(gl, this.texRibbon, 1, 1, new Float32Array([0, 0, 0, 0]));

    // Fixed texture unit bindings
    gl.useProgram(this.program);
    gl.uniform1i(this.u.uPoolTex, 0);
    gl.uniform1i(this.u.uSlotsTex, 1);
    gl.uniform1i(this.u.uCoarseTex, 2);
    gl.uniform1i(this.u.uDPoolTex, 3);
    gl.uniform1i(this.u.uDCoarseTex, 4);
    gl.uniform1i(this.u.uWaveTexA, 5);
    gl.uniform1i(this.u.uWaveTexB, 6);
    gl.uniform1i(this.u.uVolTexA, 7);
    gl.uniform1i(this.u.uVolTexB, 8);
    gl.uniform1i(this.u.uRibbonTex, 9);

    this.brick = null;
    this.poolLayout = { shift: 0, mask: 0, len: 1 };
    this.slotsLayout = { shift: 0, mask: 0, len: 1 };
    this.coarseLayout = { shift: 0, mask: 0, len: 1 };
    this.hasAdjPool = false;
    this.hasAdjCoarse = false;

    this.waveActive = false;
    this.waveDims = [1, 1];
    this.waveOrigin = [0, 0];
    this.waveSpacing = [1, 1];
    this.waveMaxAmp = 0.0;
    this.waveSymY = false;
    this.waveBlend = 0.0;
    this._waveAKey = null;
    this._waveBKey = null;
    this._waveATexDims = [1, 1];
    this._waveBTexDims = [1, 1];

    this.volActive = false;
    this.volDims = [1, 1, 1];
    this.volOrigin = [0, 0, 0];
    this.volSpacing = [1, 1, 1];
    this.volBlend = 0.0;
    this.volParams = [2.4, 0.05, 0.0, 0.0];
    this._volAKey = null;
    this._volBKey = null;
    this._volATexDims = [1, 1];
    this._volBTexDims = [1, 1];

    this.ribbonCount = 0;
    this.ribbonSegCount = 0;
    this.ribbonCoreRadius = 0.03;
    this.ribbonIntensity = 1.0;
    this.ribbonBoxMin = [0, 0, 0];
    this.ribbonBoxMax = [0, 0, 0];
    this._ribbonTexDims = [1, 1];
  }

  _queryRendererInfo() {
    const gl = this.gl;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (ext) {
      return gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || gl.getParameter(gl.RENDERER) || 'WebGL2';
    }
    return gl.getParameter(gl.RENDERER) || 'WebGL2';
  }

  /**
   * Uploads a validated Format-v2 two-level SDFBrick (and optional @grad adjoint buffers) to GPU textures.
   */
  setBrick(brick, adjoint = null) {
    validateBrick(brick);
    const gl = this.gl;
    this.brick = brick;

    const poolSrc = brick.pool.length > 0 ? brick.pool : new Float32Array([0.0]);
    const slotsSrc = brick.slots.length > 0 ? brick.slots : new Int32Array([-1]);
    const coarseSrc = brick.coarse;

    const pPack = packLinearToAtlas2D(poolSrc, this.maxTexSize);
    const sPack = packLinearToAtlas2D(slotsSrc, this.maxTexSize);
    const cPack = packLinearToAtlas2D(coarseSrc, this.maxTexSize);

    uploadR32F(gl, this.texPool, pPack.width, pPack.height, pPack.data, true);
    uploadR32I(gl, this.texSlots, sPack.width, sPack.height, sPack.data);
    uploadR32F(gl, this.texCoarse, cPack.width, cPack.height, cPack.data, true);

    this.poolLayout = { shift: pPack.shift, mask: pPack.mask, len: brick.pool.length };
    this.slotsLayout = { shift: sPack.shift, mask: sPack.mask, len: brick.slots.length };
    this.coarseLayout = { shift: cPack.shift, mask: cPack.mask, len: brick.coarse.length };

    this.setAdjoint(adjoint);
  }

  /**
   * Uploads or clears optional @grad adjoint sensitivity buffers (dPool, dCoarse) for Mode 5.
   */
  setAdjoint(adjoint) {
    const gl = this.gl;
    this.hasAdjPool = false;
    this.hasAdjCoarse = false;
    if (!adjoint || !this.brick) {
      uploadR32F(gl, this.texDPool, 1, 1, new Float32Array([0.0]), true);
      uploadR32F(gl, this.texDCoarse, 1, 1, new Float32Array([0.0]), true);
      return;
    }
    const { dPool, dCoarse } = adjoint;
    if (dPool && dPool.length === this.brick.pool.length && dPool.length > 0) {
      const dpPack = packLinearToAtlas2D(dPool, this.maxTexSize);
      uploadR32F(gl, this.texDPool, dpPack.width, dpPack.height, dpPack.data, true);
      this.hasAdjPool = true;
    } else {
      uploadR32F(gl, this.texDPool, 1, 1, new Float32Array([0.0]), true);
    }
    if (dCoarse && dCoarse.length === this.brick.coarse.length && dCoarse.length > 0) {
      const dcPack = packLinearToAtlas2D(dCoarse, this.maxTexSize);
      uploadR32F(gl, this.texDCoarse, dcPack.width, dcPack.height, dcPack.data, true);
      this.hasAdjCoarse = true;
    } else {
      uploadR32F(gl, this.texDCoarse, 1, 1, new Float32Array([0.0]), true);
    }
  }

  /**
   * Uploads a wave heightfield pair (waveA, waveB) for smooth temporal interpolation between
   * consecutive 6DOF simulation trace frames. Caches texture contents by reference/key so
   * smooth 60fps playback only uploads when integer frame index changes.
   */
  setWavePair(waveA, waveB = null, blend = 0.0, globalMaxAbsRef = 0.0) {
    const gl = this.gl;
    if (!waveA || waveA.nx < 2 || waveA.ny < 2) {
      this.waveActive = false;
      this.waveBlend = 0.0;
      return;
    }
    if (waveA.ny > this.maxTexSize || waveA.nx > this.maxTexSize) {
      throw new Error(`WaveField dims (${waveA.nx}x${waveA.ny}) exceed WebGL2 MAX_TEXTURE_SIZE (${this.maxTexSize})`);
    }

    const keyA = waveA.key ?? waveA.eta;
    if (this._waveAKey !== keyA) {
      const sameDims = this._waveATexDims[0] === waveA.ny && this._waveATexDims[1] === waveA.nx;
      uploadR32F(gl, this.texWaveA, waveA.ny, waveA.nx, waveA.eta, !sameDims);
      this._waveATexDims = [waveA.ny, waveA.nx];
      this._waveAKey = keyA;
    }

    const useB = Boolean(
      waveB &&
      blend > 1e-5 &&
      waveB.nx === waveA.nx &&
      waveB.ny === waveA.ny &&
      Math.abs(waveB.origin[0] - waveA.origin[0]) <= 1e-6 &&
      Math.abs(waveB.origin[1] - waveA.origin[1]) <= 1e-6 &&
      Math.abs(waveB.spacing[0] - waveA.spacing[0]) <= 1e-6 &&
      Math.abs(waveB.spacing[1] - waveA.spacing[1]) <= 1e-6 &&
      Boolean(waveB.symY) === Boolean(waveA.symY),
    );
    if (useB) {
      const keyB = waveB.key ?? waveB.eta;
      if (this._waveBKey !== keyB) {
        const sameDims = this._waveBTexDims[0] === waveB.ny && this._waveBTexDims[1] === waveB.nx;
        uploadR32F(gl, this.texWaveB, waveB.ny, waveB.nx, waveB.eta, !sameDims);
        this._waveBTexDims = [waveB.ny, waveB.nx];
        this._waveBKey = keyB;
      }
      this.waveBlend = Math.max(0.0, Math.min(1.0, blend));
    } else {
      this.waveBlend = 0.0;
    }

    this.waveActive = true;
    this.waveDims = [waveA.nx, waveA.ny];
    this.waveOrigin = [waveA.origin[0], waveA.origin[1]];
    this.waveSpacing = [waveA.spacing[0], waveA.spacing[1]];
    const frameMax = Math.max(waveA.maxAbsEta ?? 0, useB ? (waveB.maxAbsEta ?? 0) : 0);
    this.waveMaxAmp = Math.max(frameMax, globalMaxAbsRef || 0, 1e-5);
    this.waveSymY = Boolean(waveA.symY);
  }

  clearWave() {
    this.waveActive = false;
    this.waveBlend = 0.0;
  }

  /**
   * Uploads a 3D CFD scalar wake volume pair (R8 uint8, packed width = ny * nz, height = nx)
   * with key caching so smooth 60fps playback only uploads when integer frame index changes.
   */
  setVolumePair(volA, volB = null, blend = 0.0, params = null) {
    const gl = this.gl;
    if (!volA || volA.nx < 2 || volA.ny < 2 || volA.nz < 2) {
      this.volActive = false;
      this.volBlend = 0.0;
      return;
    }
    const texW = volA.ny * volA.nz;
    const texH = volA.nx;
    if (texW > this.maxTexSize || texH > this.maxTexSize) {
      throw new Error(`Volume tex dims (${texW}x${texH}) exceed WebGL2 MAX_TEXTURE_SIZE (${this.maxTexSize})`);
    }

    const keyA = volA.key ?? volA.data;
    if (this._volAKey !== keyA) {
      const sameDims = this._volATexDims[0] === texW && this._volATexDims[1] === texH;
      uploadR8(gl, this.texVolA, texW, texH, volA.data, !sameDims);
      this._volATexDims = [texW, texH];
      this._volAKey = keyA;
    }

    const useB = Boolean(
      volB &&
      blend > 1e-5 &&
      volB.nx === volA.nx &&
      volB.ny === volA.ny &&
      volB.nz === volA.nz,
    );
    if (useB) {
      const keyB = volB.key ?? volB.data;
      if (this._volBKey !== keyB) {
        const sameDims = this._volBTexDims[0] === texW && this._volBTexDims[1] === texH;
        uploadR8(gl, this.texVolB, texW, texH, volB.data, !sameDims);
        this._volBTexDims = [texW, texH];
        this._volBKey = keyB;
      }
      this.volBlend = Math.max(0.0, Math.min(1.0, blend));
    } else {
      this.volBlend = 0.0;
    }

    this.volActive = true;
    this.volDims = [volA.nx, volA.ny, volA.nz];
    this.volOrigin = [volA.origin[0], volA.origin[1], volA.origin[2]];
    this.volSpacing = [volA.spacing[0], volA.spacing[1], volA.spacing[2]];
    this.volParams = [
      Number(params?.densityScale ?? 2.4),
      Number(params?.threshold ?? 0.05),
      Number(params?.style ?? 0.0),
      0.0,
    ];
  }

  clearVolume() {
    this.volActive = false;
    this.volBlend = 0.0;
  }

  /**
   * Uploads trailing 3D hydrofoil tip-vortex ribbon polylines (RGBA32F, width = segCount, height = 4).
   */
  setVortexRibbons(payload) {
    const gl = this.gl;
    if (!payload || !payload.data || payload.ribbonCount <= 0 || payload.segCount < 2) {
      this.ribbonCount = 0;
      return;
    }
    const w = payload.width;
    const h = payload.height;
    const sameDims = this._ribbonTexDims[0] === w && this._ribbonTexDims[1] === h;
    uploadRGBA32F(gl, this.texRibbon, w, h, payload.data, !sameDims);
    this._ribbonTexDims = [w, h];
    this.ribbonCount = payload.ribbonCount;
    this.ribbonSegCount = payload.segCount;
    this.ribbonCoreRadius = payload.coreRadius ?? 0.032;
    this.ribbonIntensity = payload.intensity ?? 1.15;
    this.ribbonBoxMin = payload.boxMin;
    this.ribbonBoxMax = payload.boxMax;
  }

  clearVortexRibbons() {
    this.ribbonCount = 0;
  }

  /**
   * Renders one frame to the WebGL2 canvas.
   */
  render(opts = {}) {
    if (!this.brick || this.contextLost) return null;
    const gl = this.gl;
    const m = this.brick.meta;

    const width = Math.max(1, Math.floor(opts.width ?? this.canvas.width));
    const height = Math.max(1, Math.floor(opts.height ?? this.canvas.height));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }

    const mode = typeof opts.mode === 'string'
      ? (RENDER_MODES[opts.mode.toLowerCase()] ?? 0)
      : (opts.mode ?? 0);

    const cg = opts.cg ?? [0, 0, 0];
    const pivot = opts.pivot ?? [0, 0, 0];
    const quatIn = opts.quat ?? [1, 0, 0, 0];
    const demihullOffset = opts.demihullOffset ?? 0.0;
    const { rotT, rot, q } = quatToRotMatricesGL(quatIn);

    const { localMin, localMax } = computeLocalBrickBounds(m, demihullOffset);
    const { bmin, bmax } = computeWorldBrickBounds(localMin, localMax, cg, pivot, q);

    // Camera anchor modes:
    //   'rest'      -> anchor camera to rest pose (shows heave/pitch/roll/surge/sway/yaw against waves)
    //   'follow-xy' -> follow horizontal surge/sway CG while keeping vertical heave/pitch/roll visible
    //   'follow-cg' -> follow full 3D CG translation
    //   'body'      -> orbit in body frame (tracks full rotated bbox)
    const camMode = opts.cameraMode ?? (opts.lockCameraToRestPose ? 'rest' : 'follow-xy');
    const anchor = opts.cameraAnchor;
    const hasAnchorCenter = anchor && Array.isArray(anchor.center) && anchor.center.length === 3;
    const hasAnchorScale = anchor && Number.isFinite(anchor.scale) && anchor.scale > 0;
    const restCenter = hasAnchorCenter
      ? [anchor.center[0], anchor.center[1], anchor.center[2]]
      : [
          0.5 * (localMin[0] + localMax[0]),
          0.5 * (localMin[1] + localMax[1]),
          0.5 * (localMin[2] + localMax[2]),
        ];
    let center;
    let camMin = localMin;
    let camMax = localMax;
    if (camMode === 'body') {
      camMin = bmin;
      camMax = bmax;
      center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
      ];
    } else if (camMode === 'follow-cg') {
      center = [
        restCenter[0] + (cg[0] - pivot[0]),
        restCenter[1] + (cg[1] - pivot[1]),
        restCenter[2] + (cg[2] - pivot[2]),
      ];
    } else if (camMode === 'follow-xy') {
      center = [
        restCenter[0] + (cg[0] - pivot[0]),
        restCenter[1] + (cg[1] - pivot[1]),
        restCenter[2],
      ];
    } else {
      center = restCenter;
    }

    const courseYawRad = Number.isFinite(opts.courseYawRad)
      ? opts.courseYawRad
      : (opts.envMotion && Number.isFinite(opts.envMotion.courseYawRad)
          ? opts.envMotion.courseYawRad
          : 0.0);

    const panIn = opts.panOffset ?? [0, 0, 0];
    let panOffset = panIn;
    if (camMode !== 'body' && Math.abs(courseYawRad) > 1e-6) {
      const cY = Math.cos(courseYawRad);
      const sY = Math.sin(courseYawRad);
      panOffset = [
        panIn[0] * cY + panIn[1] * sY,
        -panIn[0] * sY + panIn[1] * cY,
        panIn[2],
      ];
    }
    const lookAt = v3Add(center, panOffset);
    const hullScale = (camMode !== 'body' && hasAnchorScale)
      ? anchor.scale
      : Math.max(
          camMax[0] - camMin[0],
          camMax[1] - camMin[1],
          camMax[2] - camMin[2],
          1e-3,
        );

    // Keep camera compass azimuth anchored in the Earth frame (`az_tank = az_earth - courseYaw`)
    // in non-body modes so coastline, buoys, and incoming wave crests stay steady on screen
    // while the boat visibly swings through its turn.
    const azBase = ((opts.azimuthDeg ?? -130.0) * Math.PI) / 180.0;
    const az = camMode === 'body' ? azBase : (azBase - courseYawRad);
    const el = (Math.max(-85.0, Math.min(85.0, opts.elevationDeg ?? 22.0)) * Math.PI) / 180.0;
    const dist = Math.max(0.35, opts.distanceScale ?? 1.75) * hullScale;
    const tanHalfFov = opts.tanHalfFov ?? 0.42;

    let eye = [
      lookAt[0] + dist * Math.cos(el) * Math.cos(az),
      lookAt[1] + dist * Math.cos(el) * Math.sin(az),
      lookAt[2] + dist * Math.sin(el),
    ];
    let upHint = [0, 0, 1];
    if (camMode === 'body') {
      const relEye = quatRotateVec(q, v3Sub(eye, lookAt));
      eye = v3Add(lookAt, relEye);
      upHint = quatRotateVec(q, [0, 0, 1]);
    }
    const { fwd, right, camUp } = computeCameraBasis(eye, lookAt, upHint);

    const hRef = Math.max(Math.min(m.spacing[0], m.spacing[1], m.spacing[2]), 1e-5);
    const hCoarse = Math.max(m.coarse.spacing[0], m.coarse.spacing[1], m.coarse.spacing[2]);
    const fineBand = m.band > 0.0 ? m.band : 3.5 * hRef;
    const fineBandGuard = fineBand > 0.0 ? fineBand + 1.75 * hCoarse : 0.0;

    const sliceNormal = opts.sliceNormal ?? [0, 1, 0];
    const sliceOffset = opts.sliceOffset ?? center[1];
    const dxCutcell = opts.dxCutcell ?? Math.max(hRef, 0.015 * hullScale);
    const baseEpsSdf = m.epsSdf ?? 1.7 * hRef;
    // Ensure Mode 1 cut-cell smoothstep band spans at least one voxel so surface voxels never drop out
    const epsSdf = mode === 1 ? Math.max(baseEpsSdf, 0.85 * dxCutcell) : baseEpsSdf;
    const showWater = opts.showWater ?? true;
    const showLines = opts.showLines ?? false;
    const lineSpacing = opts.lineSpacing ?? Math.max(0.2 * hullScale, 0.05);
    const showFloor = opts.showFloor ?? false;
    const waveAmpScale = opts.waveAmpScale ?? 1.0;
    const adjScale = opts.adjScale ?? 1.0;
    const ssaa = (opts.ssaa ?? 1) >= 2 ? 2 : 1;

    gl.viewport(0, 0, width, height);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.texPool);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.texSlots);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.texCoarse);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.texDPool);
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, this.texDCoarse);
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, this.texWaveA);
    gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, this.texWaveB);
    gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, this.texVolA);
    gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, this.texVolB);
    gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, this.texRibbon);

    const u = this.u;
    gl.uniform1i(u.uPoolMask, this.poolLayout.mask);
    gl.uniform1i(u.uPoolShift, this.poolLayout.shift);
    gl.uniform1i(u.uPoolLen, this.poolLayout.len);
    gl.uniform1i(u.uSlotsMask, this.slotsLayout.mask);
    gl.uniform1i(u.uSlotsShift, this.slotsLayout.shift);
    gl.uniform1i(u.uSlotsLen, this.slotsLayout.len);
    gl.uniform1i(u.uCoarseMask, this.coarseLayout.mask);
    gl.uniform1i(u.uCoarseShift, this.coarseLayout.shift);
    gl.uniform1i(u.uCoarseLen, this.coarseLayout.len);

    gl.uniform1i(u.uHasAdjPool, mode === 5 && this.hasAdjPool ? 1 : 0);
    gl.uniform1i(u.uHasAdjCoarse, mode === 5 && this.hasAdjCoarse ? 1 : 0);

    gl.uniform3i(u.uFineDims, m.dims[0], m.dims[1], m.dims[2]);
    gl.uniform3f(u.uFineOrigin, m.origin[0], m.origin[1], m.origin[2]);
    gl.uniform3f(u.uFineSpacing, m.spacing[0], m.spacing[1], m.spacing[2]);
    gl.uniform3f(u.uInvFineSpacing, 1 / m.spacing[0], 1 / m.spacing[1], 1 / m.spacing[2]);
    gl.uniform1i(u.uBlockSize, m.blockSize);
    gl.uniform3i(u.uBlockDims, m.blockDims[0], m.blockDims[1], m.blockDims[2]);

    gl.uniform3i(u.uCoarseDims, m.coarse.dims[0], m.coarse.dims[1], m.coarse.dims[2]);
    gl.uniform3f(u.uCoarseOrigin, m.coarse.origin[0], m.coarse.origin[1], m.coarse.origin[2]);
    gl.uniform3f(u.uCoarseSpacing, m.coarse.spacing[0], m.coarse.spacing[1], m.coarse.spacing[2]);
    gl.uniform3f(
      u.uInvCoarseSpacing,
      1 / m.coarse.spacing[0],
      1 / m.coarse.spacing[1],
      1 / m.coarse.spacing[2],
    );

    gl.uniform1i(u.uSymAxis, m.symAxis);
    gl.uniform1f(u.uSymValue, m.symValue);
    gl.uniform1f(u.uFineBandGuard, fineBandGuard);

    gl.uniform3f(u.uCg, cg[0], cg[1], cg[2]);
    gl.uniform3f(u.uPivot, pivot[0], pivot[1], pivot[2]);
    gl.uniformMatrix3fv(u.uRotT, false, rotT);
    gl.uniformMatrix3fv(u.uRot, false, rot);
    gl.uniform1f(u.uDemihullOffset, demihullOffset);

    gl.uniform1f(u.uWaveBlend, this.waveBlend);
    gl.uniform1i(u.uWaveActive, this.waveActive ? 1 : 0);
    gl.uniform2i(u.uWaveDims, this.waveDims[0], this.waveDims[1]);
    gl.uniform2f(u.uWaveOrigin, this.waveOrigin[0], this.waveOrigin[1]);
    gl.uniform2f(u.uWaveSpacing, this.waveSpacing[0], this.waveSpacing[1]);
    gl.uniform1f(u.uWaveMaxAmp, this.waveMaxAmp);
    gl.uniform1f(u.uWaveAmpScale, waveAmpScale);
    gl.uniform1i(u.uWaveSymY, this.waveSymY ? 1 : 0);

    gl.uniform2f(u.uResolution, width, height);
    gl.uniform1i(u.uMode, mode);
    gl.uniform3f(u.uEye, eye[0], eye[1], eye[2]);
    gl.uniform3f(u.uCamFwd, fwd[0], fwd[1], fwd[2]);
    gl.uniform3f(u.uCamRight, right[0], right[1], right[2]);
    gl.uniform3f(u.uCamUp, camUp[0], camUp[1], camUp[2]);
    gl.uniform3f(u.uUpHint, upHint[0], upHint[1], upHint[2]);
    gl.uniform1f(u.uTanHalfFov, tanHalfFov);
    gl.uniform3f(u.uBoxMin, bmin[0], bmin[1], bmin[2]);
    gl.uniform3f(u.uBoxMax, bmax[0], bmax[1], bmax[2]);
    gl.uniform1f(u.uDx, dxCutcell);
    gl.uniform1f(u.uEpsSdf, epsSdf);
    gl.uniform3f(u.uSliceNormal, sliceNormal[0], sliceNormal[1], sliceNormal[2]);
    gl.uniform1f(u.uSliceOffset, sliceOffset);
    gl.uniform1f(u.uSceneScale, hullScale);
    gl.uniform1i(u.uShowWater, showWater ? 1 : 0);
    gl.uniform1i(u.uShowLines, showLines ? 1 : 0);
    gl.uniform1f(u.uLineSpacing, lineSpacing);
    gl.uniform1i(u.uShowFloor, showFloor ? 1 : 0);
    gl.uniform1f(u.uFloorZ, camMin[2]);
    gl.uniform1f(u.uAdjScale, adjScale);
    gl.uniform1i(u.uSsaa, ssaa);

    const pw = opts.propwash;
    if (pw && pw.radius > 0) {
      const po = pw.origin ?? [0, 0, 0];
      gl.uniform3f(u.uPropOrigin, po[0], po[1], po[2]);
      gl.uniform4f(u.uPropParams, pw.radius, pw.pitch ?? 0.25, pw.ct ?? 0.7, pw.wakeLen ?? 1.0);
      // Extract shaft spin angle around +x from quaternion (positive spinAng = negative rotation around +x)
      const spinAng = -2.0 * Math.atan2(q[1], q[0]);
      gl.uniform4f(u.uPropSpin, pw.blades ?? 5, spinAng, pw.tipPhaseRad ?? 1.76, opts.simTime ?? 0);
      const rud = pw.rudder;
      if (rud && rud.chord > 0) {
        const helmRad = ((rud.helmDeg ?? 14.0) * Math.PI) / 180.0;
        gl.uniform4f(u.uRudderParams, rud.x ?? 0.25, rud.chord, helmRad, 1.0);
        gl.uniform4f(u.uRudderZ, rud.zMin ?? -0.32, rud.zMax ?? -0.04, rud.stockZTop ?? 0.06, rud.y ?? 0.0);
      } else {
        gl.uniform4f(u.uRudderParams, 0, 0.1, 0, 0);
        gl.uniform4f(u.uRudderZ, -0.3, -0.05, 0.05, 0);
      }
    } else {
      gl.uniform3f(u.uPropOrigin, 0, 0, 0);
      gl.uniform4f(u.uPropParams, 0, 1, 0, 1);
      gl.uniform4f(u.uPropSpin, 5, 0, 0, 0);
      gl.uniform4f(u.uRudderParams, 0, 0.1, 0, 0);
      gl.uniform4f(u.uRudderZ, -0.3, -0.05, 0.05, 0);
    }

    gl.uniform1f(u.uVolBlend, this.volBlend);
    gl.uniform1i(u.uVolActive, this.volActive ? 1 : 0);
    gl.uniform3i(u.uVolDims, this.volDims[0], this.volDims[1], this.volDims[2]);
    gl.uniform3f(u.uVolOrigin, this.volOrigin[0], this.volOrigin[1], this.volOrigin[2]);
    gl.uniform3f(u.uVolSpacing, this.volSpacing[0], this.volSpacing[1], this.volSpacing[2]);
    gl.uniform4f(u.uVolParams, this.volParams[0], this.volParams[1], this.volParams[2], this.volParams[3]);

    gl.uniform4f(
      u.uRibbonParams,
      this.ribbonCount,
      this.ribbonSegCount,
      this.ribbonCoreRadius,
      this.ribbonIntensity,
    );
    gl.uniform3f(u.uRibbonBoxMin, this.ribbonBoxMin[0], this.ribbonBoxMin[1], this.ribbonBoxMin[2]);
    gl.uniform3f(u.uRibbonBoxMax, this.ribbonBoxMax[0], this.ribbonBoxMax[1], this.ribbonBoxMax[2]);

    const wf = opts.wakeFx;
    if (wf && (wf.speedMps > 0 || wf.foamStrength > 0)) {
      const struts = Array.isArray(wf.struts) ? wf.struts : [];
      gl.uniform4f(
        u.uWakeParams,
        wf.speedMps ?? 1.5,
        wf.foamStrength ?? 0.0,
        wf.hullHalfLen ?? 1.5,
        wf.plumeDepth ?? 0.0,
      );
      gl.uniform4f(
        u.uWakeExtra,
        opts.simTime ?? 0.0,
        wf.sternX ?? wf.hullHalfLen ?? 1.5,
        wf.wakeHalfWidth ?? 0.25,
        Math.min(2, struts.length),
      );
      gl.uniform2f(u.uStrutX, struts[0] ?? 0.0, struts[1] ?? 0.0);
    } else {
      gl.uniform4f(u.uWakeParams, 0, 0, 1, 0);
      gl.uniform4f(u.uWakeExtra, opts.simTime ?? 0.0, 1, 0.2, 0);
      gl.uniform2f(u.uStrutX, 0, 0);
    }

    const env = opts.envMotion;
    if (env && env.enabled !== false && showWater) {
      const buoyLaneY = env.buoyLaneY ?? Math.max(1.06 * hullScale, 2.3);
      const buoySpacing = env.buoySpacing ?? Math.max(1.85 * hullScale, 4.5);
      const buoyRadius = env.buoyRadius ?? Math.max(0.075, Math.min(0.135, 0.034 * hullScale));
      const shoreDist = env.shoreDist ?? Math.max(21.5 * hullScale, 55.0);
      const shoreHeight = env.shoreHeight ?? Math.max(1.85 * hullScale, 5.2);
      const speedMps = env.speedMps ?? 1.5;
      const simTime = opts.simTime ?? 0.0;
      const courseYaw = Number.isFinite(env.courseYawRad) ? env.courseYawRad : 0.0;
      const shipX = Array.isArray(env.shipXY) && Number.isFinite(env.shipXY[0])
        ? env.shipXY[0]
        : -speedMps * simTime;
      const shipY = Array.isArray(env.shipXY) && Number.isFinite(env.shipXY[1])
        ? env.shipXY[1]
        : 0.0;
      gl.uniform4f(u.uEnvParams, 1.0, speedMps, simTime, buoyLaneY);
      gl.uniform4f(u.uEnvStyle, buoySpacing, buoyRadius, shoreDist, shoreHeight);
      gl.uniform4f(u.uEnvPose, Math.cos(courseYaw), Math.sin(courseYaw), shipX, shipY);
    } else {
      gl.uniform4f(u.uEnvParams, 0, 0, 0, 3.0);
      gl.uniform4f(u.uEnvStyle, 6.0, 0.14, 60.0, 10.0);
      gl.uniform4f(u.uEnvPose, 1.0, 0.0, 0.0, 0.0);
    }

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return { width, height, hullScale, center: restCenter, localMin, localMax, bmin, bmax };
  }

  /**
   * Renders a frame (optionally at 2x SSAA) and returns a PNG data URL immediately before buffer swap.
   */
  capturePngDataUrl(opts = {}) {
    this.render({ ...opts, ssaa: opts.ssaa ?? 2 });
    this.gl.finish();
    return this.canvas.toDataURL('image/png');
  }

  dispose() {
    this.canvas.removeEventListener('webglcontextlost', this._onContextLost, false);
    const gl = this.gl;
    if (!gl.isContextLost()) {
      gl.deleteTexture(this.texPool);
      gl.deleteTexture(this.texSlots);
      gl.deleteTexture(this.texCoarse);
      gl.deleteTexture(this.texDPool);
      gl.deleteTexture(this.texDCoarse);
      gl.deleteTexture(this.texWaveA);
      gl.deleteTexture(this.texWaveB);
      gl.deleteTexture(this.texVolA);
      gl.deleteTexture(this.texVolB);
      gl.deleteTexture(this.texRibbon);
      gl.deleteVertexArray(this.vao);
      gl.deleteProgram(this.program);
      const loseExt = gl.getExtension('WEBGL_lose_context');
      if (loseExt) loseExt.loseContext();
    }
  }
}
