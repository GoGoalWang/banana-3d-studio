import {
  FULLSCREEN_VS,
  RELIGHT_FS,
  MESH_VS,
  MESH_FS,
  CLOUD_VS,
  CLOUD_FS,
  CARD_VS,
  CARD_FS,
} from "./shaders.js";
import {
  loadImageFromFile,
  smartClassifyFiles,
  buildUserGBuffer,
  exportPointCloudPLY,
} from "./processor.js";
import { I18N, PROMPTS } from "./i18n.js";

// =========================================================================
// Matrix Math Utilities
// =========================================================================
function mat4Identity() {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}
function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}
function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}
function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const m = new Float32Array(16);
  m[0] = xx; m[4] = xy; m[8] = xz; m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  m[1] = yx; m[5] = yy; m[9] = yz; m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  m[2] = zx; m[6] = zy; m[10] = zz; m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  m[3] = 0; m[7] = 0; m[11] = 0; m[15] = 1;
  return m;
}
function mat4Translate(x, y, z) {
  const m = mat4Identity();
  m[12] = x; m[13] = y; m[14] = z;
  return m;
}
function mat4RotateY(rad) {
  const m = mat4Identity(), c = Math.cos(rad), s = Math.sin(rad);
  m[0] = c; m[8] = s; m[2] = -s; m[10] = c;
  return m;
}
function mat4RotateX(rad) {
  const m = mat4Identity(), c = Math.cos(rad), s = Math.sin(rad);
  m[5] = c; m[9] = -s; m[6] = s; m[10] = c;
  return m;
}
function mat4Scale(sx, sy, sz) {
  const m = mat4Identity();
  m[0] = sx; m[5] = sy; m[10] = sz;
  return m;
}

function rgbToHex(rgb) {
  return (
    "#" +
    rgb
      .map((v) => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, "0"))
      .join("")
  );
}
function hexToRgb(hex) {
  const h = hex.replace("#", "");
  return [
    parseInt(h.slice(0, 2), 16) / 255,
    parseInt(h.slice(2, 4), 16) / 255,
    parseInt(h.slice(4, 6), 16) / 255,
  ];
}

// =========================================================================
// Lighting Presets
// =========================================================================
const PRESETS = {
  torch: {
    light0Color: [1.0, 0.82, 0.5],
    light0Intensity: 2.35,
    light0Radius: 0.78,
    light0Z: 0.78,
    light1Color: [0.32, 0.56, 1.0],
    light1Intensity: 0.28,
    light1Pos: [0.85, 0.2, 0.95],
    light2Color: [0.95, 0.35, 0.6],
    light2Intensity: 0.12,
    light2Pos: [0.15, 0.85, 0.9],
    ambientColor: [0.28, 0.36, 0.54],
    ambientStrength: 0.09,
    shadowStrength: 0.96,
    emissiveBoost: 0.38,
    specularBoost: 1.35,
    aoStrength: 0.82,
    exposure: 1.06,
    scanline: 0.0,
  },
  vice: {
    light0Color: [1.0, 0.22, 0.64],
    light0Intensity: 2.15,
    light0Radius: 0.95,
    light0Z: 0.82,
    light1Color: [0.06, 0.88, 1.0],
    light1Intensity: 1.75,
    light1Pos: [0.22, 0.48, 0.86],
    light2Color: [1.0, 0.58, 0.16],
    light2Intensity: 0.75,
    light2Pos: [0.78, 0.82, 0.92],
    ambientColor: [0.2, 0.14, 0.38],
    ambientStrength: 0.15,
    shadowStrength: 0.92,
    emissiveBoost: 1.25,
    specularBoost: 1.65,
    aoStrength: 0.84,
    exposure: 1.02,
    scanline: 0.0,
  },
  golden: {
    light0Color: [1.0, 0.62, 0.28],
    light0Intensity: 2.85,
    light0Radius: 1.35,
    light0Z: 0.76,
    light1Color: [0.42, 0.62, 0.98],
    light1Intensity: 0.65,
    light1Pos: [0.88, 0.18, 1.1],
    light2Color: [1.0, 0.4, 0.25],
    light2Intensity: 0.38,
    light2Pos: [0.12, 0.62, 0.7],
    ambientColor: [0.52, 0.44, 0.5],
    ambientStrength: 0.28,
    shadowStrength: 0.92,
    emissiveBoost: 0.42,
    specularBoost: 1.35,
    aoStrength: 0.72,
    exposure: 1.06,
    scanline: 0.0,
  },
  cyber: {
    light0Color: [0.32, 0.86, 1.0],
    light0Intensity: 2.25,
    light0Radius: 1.0,
    light0Z: 0.8,
    light1Color: [1.0, 0.16, 0.52],
    light1Intensity: 1.55,
    light1Pos: [0.75, 0.58, 0.82],
    light2Color: [0.15, 1.0, 0.58],
    light2Intensity: 0.95,
    light2Pos: [0.46, 0.62, 0.92],
    ambientColor: [0.12, 0.2, 0.36],
    ambientStrength: 0.11,
    shadowStrength: 0.93,
    emissiveBoost: 1.55,
    specularBoost: 1.95,
    aoStrength: 0.85,
    exposure: 1.08,
    scanline: 0.0,
  },
  studio: {
    light0Color: [1.0, 0.96, 0.9],
    light0Intensity: 1.45,
    light0Radius: 1.6,
    light0Z: 1.05,
    light1Color: [0.75, 0.88, 1.0],
    light1Intensity: 0.55,
    light1Pos: [0.2, 0.15, 1.1],
    light2Color: [1.0, 0.88, 0.72],
    light2Intensity: 0.38,
    light2Pos: [0.85, 0.8, 1.05],
    ambientColor: [0.82, 0.86, 0.95],
    ambientStrength: 0.72,
    shadowStrength: 0.58,
    emissiveBoost: 0.18,
    specularBoost: 0.9,
    aoStrength: 0.55,
    exposure: 1.05,
    scanline: 0.0,
  },
  hologram: {
    light0Color: [0.22, 0.96, 1.0],
    light0Intensity: 2.55,
    light0Radius: 1.1,
    light0Z: 0.84,
    light1Color: [0.78, 0.28, 1.0],
    light1Intensity: 1.65,
    light1Pos: [0.72, 0.35, 0.92],
    light2Color: [0.0, 1.0, 0.65],
    light2Intensity: 0.72,
    light2Pos: [0.3, 0.75, 0.88],
    ambientColor: [0.16, 0.26, 0.46],
    ambientStrength: 0.15,
    shadowStrength: 0.9,
    emissiveBoost: 1.35,
    specularBoost: 1.8,
    aoStrength: 0.85,
    exposure: 1.08,
    scanline: 0.95,
  },
};

const DEMO_ASSETS = {
  photo: "./assets/demo/photo.webp",
  photoAlt: "./assets/demo/photo.webp",
  depthPhys: "./assets/demo/depth_physical_rg16.png",
  depthPortal: "./assets/demo/depth_portal_rg16.png",
  normPhys: "./assets/demo/normals_physical.webp",
  normPortal: "./assets/demo/normals_portal.webp",
  pbrMask: "./assets/demo/pbr_mask.webp",
  semVis: "./assets/demo/semantic_vis.webp",
  turboPhys: "./assets/demo/depth_physical_turbo.webp",
  turboPortal: "./assets/demo/depth_portal_turbo.webp",
  bgPhotoPhys: "./assets/demo/bg_photo_phys.webp",
  bgDepthPhys: "./assets/demo/bg_depth_phys_rg16.png",
  bgPhotoPortal: "./assets/demo/bg_photo_portal.webp",
  bgDepthPortal: "./assets/demo/bg_depth_portal_rg16.png",
};

const SOHO_ASSETS = {
  photo: "./assets/soho/photo_day.webp",
  photoAlt: "./assets/soho/photo_night.webp",
  depthPhys: "./assets/soho/depth_rg16.png",
  depthPortal: "./assets/soho/depth_rg16.png",
  normPhys: "./assets/soho/normals.webp",
  normPortal: "./assets/soho/normals.webp",
  pbrMask: "./assets/soho/pbr_mask.webp",
  semVis: "./assets/soho/semantic_vis.webp",
  turboPhys: "./assets/soho/depth_turbo.webp",
  turboPortal: "./assets/soho/depth_turbo.webp",
  bgPhotoPhys: "./assets/soho/bg_day.webp",
  bgDepthPhys: "./assets/soho/bg_depth_rg16.png",
  bgPhotoPortal: "./assets/soho/bg_night.webp",
  bgDepthPortal: "./assets/soho/bg_depth_rg16.png",
};

// =========================================================================
// WebGL2 Setup
// =========================================================================
const canvas = document.getElementById("gl-canvas");
const gl = canvas.getContext("webgl2", {
  antialias: true,
  alpha: false,
  preserveDrawingBuffer: true,
  powerPreference: "high-performance",
});
if (!gl) {
  document.getElementById("loader-text").textContent = "WebGL2 is required. Please use Chrome, Safari, Edge, or Firefox.";
  throw new Error("WebGL2 unsupported");
}

function compileShader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    console.error(gl.getShaderInfoLog(s));
    throw new Error(gl.getShaderInfoLog(s));
  }
  return s;
}

function createProgram(vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {};
  const count = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < count; i++) {
    const info = gl.getActiveUniform(p, i);
    u[info.name] = gl.getUniformLocation(p, info.name);
  }
  return { program: p, u };
}

const progRelight = createProgram(FULLSCREEN_VS, RELIGHT_FS);
const progMesh = createProgram(MESH_VS, MESH_FS);
const progCloud = createProgram(CLOUD_VS, CLOUD_FS);
const progCard = createProgram(CARD_VS, CARD_FS);
const emptyVao = gl.createVertexArray();

function buildGridGeometry(cols, rows, indexed = true, jitter = false) {
  const verts = new Float32Array(cols * rows * 2);
  let k = 0;
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      let u = x / (cols - 1);
      let v = y / (rows - 1);
      if (jitter) {
        const idx = y * cols + x;
        u = Math.max(0.001, Math.min(0.999, u + (((idx * 0.7548776662) % 1) - 0.5) / cols));
        v = Math.max(0.001, Math.min(0.999, v + (((idx * 0.5698402909) % 1) - 0.5) / rows));
      }
      verts[k++] = u;
      verts[k++] = v;
    }
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  let indexCount = 0;
  if (indexed) {
    const indices = new Uint32Array((cols - 1) * (rows - 1) * 6);
    let idx = 0;
    for (let y = 0; y < rows - 1; y++) {
      for (let x = 0; x < cols - 1; x++) {
        const a = y * cols + x, b = a + 1, c = a + cols, d = c + 1;
        indices[idx++] = a; indices[idx++] = c; indices[idx++] = b;
        indices[idx++] = b; indices[idx++] = c; indices[idx++] = d;
      }
    }
    const ebo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    indexCount = indices.length;
  }
  gl.bindVertexArray(null);
  return { vao, vertexCount: cols * rows, indexCount };
}

function buildUnitCardQuad() {
  const data = new Float32Array([
    -1, -1, 0, 1,
     1, -1, 1, 1,
    -1,  1, 0, 0,
     1,  1, 1, 0,
  ]);
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 16, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 16, 8);
  gl.bindVertexArray(null);
  return vao;
}

const meshGeo = buildGridGeometry(448, 252, true, false);
const cloudGeo = buildGridGeometry(768, 432, false, true); // 331,776 GPU points!
const cardVao = buildUnitCardQuad();

// =========================================================================
// Texture Management (supports instant hot-swap when user drops 3 maps!)
// =========================================================================
const textures = {};
const cpuSamplers = {};

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to load " + src));
    img.src = src;
  });
}

function uploadGLTexture(key, source, filter = gl.LINEAR) {
  if (textures[key]) gl.deleteTexture(textures[key]);
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  textures[key] = tex;
}

function makeCpuSampler(source, maxW = 480) {
  const sw = source.naturalWidth || source.width;
  const sh = source.naturalHeight || source.height;
  const sc = Math.min(1, maxW / Math.max(sw, sh));
  const w = Math.max(32, Math.round(sw * sc));
  const h = Math.max(32, Math.round(sh * sc));
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, w, h);
  return { w, h, data: ctx.getImageData(0, 0, w, h).data };
}

// =========================================================================
// Application State
// =========================================================================
const state = {
  lang: "zh",
  activeSceneId: "hk", // "hk" | "soho" | "custom"
  sceneName: "HK × GTA VI",
  aspect: 16 / 9,
  hasDualDepth: true,
  isDayNightScene: false,
  dayNight: 0.0,
  targetDayNight: 0.0,
  mode: "relight",
  preset: "torch",

  portalMorph: 0.0,
  targetPortalMorph: 0.0,
  portalPulse: 0.0,
  depthScale: 1.0,
  invertDepth: false,
  flipNormalX: false,
  flipNormalY: false,
  parallaxEnabled: true,
  showLightOrb: true,
  lightPinned: false,
  director: false,

  light0Uv: [0.46, 0.56],
  targetLight0Uv: [0.46, 0.56],
  light0Z: 0.78,
  light0Color: [...PRESETS.torch.light0Color],
  light0Intensity: PRESETS.torch.light0Intensity,
  light0Radius: PRESETS.torch.light0Radius,

  light1Pos: [...PRESETS.torch.light1Pos],
  light1Color: [...PRESETS.torch.light1Color],
  light1Intensity: PRESETS.torch.light1Intensity,

  light2Pos: [...PRESETS.torch.light2Pos],
  light2Color: [...PRESETS.torch.light2Color],
  light2Intensity: PRESETS.torch.light2Intensity,

  ambientColor: [...PRESETS.torch.ambientColor],
  ambientStrength: PRESETS.torch.ambientStrength,
  shadowStrength: PRESETS.torch.shadowStrength,
  emissiveBoost: PRESETS.torch.emissiveBoost,
  specularBoost: PRESETS.torch.specularBoost,
  aoStrength: PRESETS.torch.aoStrength,
  exposure: PRESETS.torch.exposure,
  scanline: 0.0,

  camOffset: [0, 0],
  targetCamOffset: [0, 0],

  orbitYaw: -0.34,
  orbitPitch: 0.1,
  orbitDist: 3.15,
  orbitTarget: [0, 0, 0],
  targetYaw: -0.34,
  targetPitch: 0.1,
  targetDist: 3.15,
  edgeCut: 0.54,
  pointSize: 4.6,
  geoColorMode: 0,

  compareMode: 0,
  compareLayer: 2,
  splitX: 0.5,
  mouseUv: [0.5, 0.5],

  mergeActive: true,
  mergeStart: 0,
  mergeDuration: 3.4,
};

// =========================================================================
// Toast + Localization
// =========================================================================
let toastTimer = null;
function showToast(msg, ms = 2800) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), ms);
}

function applyLang(lang) {
  state.lang = lang;
  const dict = I18N[lang];
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (dict[k]) el.textContent = dict[k];
  });
  document.getElementById("btn-lang").textContent = lang === "zh" ? "EN" : "中文";
  updateModeHint();
}

// =========================================================================
// UI Controls
// =========================================================================
const elLoader = document.getElementById("loader");
const elMergeBanner = document.getElementById("merge-banner");
const elDualLabels = document.getElementById("dual-labels");
const elDockHint = document.getElementById("dock-hint");
const elPanel = document.getElementById("studio-panel");
const btnPortalToggle = document.getElementById("btn-portal-toggle");
const btnDirector = document.getElementById("btn-director");
const btnPanelToggle = document.getElementById("btn-panel-toggle");

const slPortal = document.getElementById("sl-portal");
const slDayNight = document.getElementById("sl-daynight");
const slDepth = document.getElementById("sl-depth");
const slLz = document.getElementById("sl-lz");
const slLint = document.getElementById("sl-lint");
const slShadow = document.getElementById("sl-shadow");
const slEmissive = document.getElementById("sl-emissive");
const slAmb = document.getElementById("sl-amb");
const slEdgecut = document.getElementById("sl-edgecut");
const slPtsize = document.getElementById("sl-ptsize");
const inpLightColor = document.getElementById("inp-light-color");

function syncSliders() {
  slPortal.value = Math.round(state.targetPortalMorph * 100);
  document.getElementById("val-portal").textContent = `${slPortal.value}%`;
  slDepth.value = Math.round(state.depthScale * 100);
  document.getElementById("val-depth").textContent = `${state.depthScale.toFixed(2)}×`;
  slLz.value = Math.round(state.light0Z * 100);
  document.getElementById("val-lz").textContent = state.light0Z.toFixed(2);
  slLint.value = Math.round(state.light0Intensity * 100);
  document.getElementById("val-lint").textContent = state.light0Intensity.toFixed(2);
  slShadow.value = Math.round(state.shadowStrength * 100);
  document.getElementById("val-shadow").textContent = `${Math.round(state.shadowStrength * 100)}%`;
  slEmissive.value = Math.round(state.emissiveBoost * 100);
  document.getElementById("val-emissive").textContent = state.emissiveBoost.toFixed(2);
  slAmb.value = Math.round(state.ambientStrength * 100);
  document.getElementById("val-amb").textContent = state.ambientStrength.toFixed(2);
  slEdgecut.value = Math.round(state.edgeCut * 100);
  document.getElementById("val-edgecut").textContent = `${Math.round(state.edgeCut * 100)}%`;
  slPtsize.value = Math.round(state.pointSize * 10);
  document.getElementById("val-ptsize").textContent = `${state.pointSize.toFixed(1)}px`;
  inpLightColor.value = rgbToHex(state.light0Color);

  document.getElementById("chk-invert-depth").checked = state.invertDepth;
  document.getElementById("chk-flip-nx").checked = state.flipNormalX;
  document.getElementById("chk-flip-ny").checked = state.flipNormalY;
  document.getElementById("tele-scene").textContent = state.sceneName;

  btnPortalToggle.classList.toggle("active", state.isDayNightScene ? state.targetDayNight > 0.5 : state.targetPortalMorph > 0.5);
  btnPortalToggle.style.display = (state.hasDualDepth || state.isDayNightScene) ? "" : "none";
  btnPortalToggle.textContent = state.isDayNightScene ? I18N[state.lang].btnDayNight : I18N[state.lang].btnPortal;
  document.getElementById("row-portal-morph").style.display = state.hasDualDepth ? "" : "none";
  document.getElementById("val-portal").style.display = state.hasDualDepth ? "" : "none";
  document.getElementById("row-daynight").style.display = state.isDayNightScene ? "" : "none";
  if (state.isDayNightScene) {
    slDayNight.value = Math.round(state.targetDayNight * 100);
    const dn = state.targetDayNight;
    document.getElementById("val-daynight").textContent = dn < 0.25 ? `☀️ ${slDayNight.value}%` : dn > 0.75 ? `🌙 ${slDayNight.value}%` : `🌅 ${slDayNight.value}%`;
  }
  document.querySelectorAll("#scene-switcher .scene-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.scene === state.activeSceneId);
  });
  // Update Dual Point Cloud banner labels dynamically for Day/Night vs Dual-Depth!
  const dualSpans = document.querySelectorAll("#dual-labels .dual-pill span:last-child");
  if (dualSpans.length >= 2) {
    dualSpans[0].textContent = state.isDayNightScene ? I18N[state.lang].dualDayLeft : I18N[state.lang].dualLeft;
    dualSpans[1].textContent = state.isDayNightScene ? I18N[state.lang].dualNightRight : I18N[state.lang].dualRight;
  }
}

function applyPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  state.preset = key;
  state.light0Color = [...p.light0Color];
  state.light0Intensity = p.light0Intensity;
  state.light0Radius = p.light0Radius;
  state.light0Z = p.light0Z;
  state.light1Color = [...p.light1Color];
  state.light1Intensity = p.light1Intensity;
  state.light1Pos = [...p.light1Pos];
  state.light2Color = [...p.light2Color];
  state.light2Intensity = p.light2Intensity;
  state.light2Pos = [...p.light2Pos];
  state.ambientColor = [...p.ambientColor];
  state.ambientStrength = p.ambientStrength;
  state.shadowStrength = p.shadowStrength;
  state.emissiveBoost = p.emissiveBoost;
  state.specularBoost = p.specularBoost;
  state.aoStrength = p.aoStrength;
  state.exposure = p.exposure;
  state.scanline = p.scanline;
  document.querySelectorAll("#preset-grid .preset-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === key);
  });
  syncSliders();
}

function updateModeHint() {
  const d = I18N[state.lang];
  const map = {
    relight: d.hintRelight,
    mesh: d.hintMesh,
    cloud: d.hintCloud,
    dualcloud: d.hintDual,
  };
  elDockHint.textContent = map[state.mode] || d.hintInspector;
}

function setMode(mode) {
  state.mode = mode;
  state.mergeActive = false;
  elMergeBanner.style.transition = "none";
  elMergeBanner.classList.remove("visible");
  requestAnimationFrame(() => { elMergeBanner.style.transition = ""; });

  document.querySelectorAll("#mode-pills .mode-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });
  const is3D = mode === "mesh" || mode === "cloud" || mode === "dualcloud";
  canvas.classList.toggle("orbit-cursor", is3D);
  elDualLabels.classList.toggle("visible", mode === "dualcloud");
  if (mode === "dualcloud") {
    elPanel.classList.add("collapsed");
    btnPanelToggle.classList.remove("active");
  }
  updateModeHint();
}

document.getElementById("preset-grid").addEventListener("click", (e) => {
  const btn = e.target.closest(".preset-btn");
  if (btn) applyPreset(btn.dataset.preset);
});
document.getElementById("mode-pills").addEventListener("click", (e) => {
  const btn = e.target.closest(".mode-pill");
  if (btn) setMode(btn.dataset.mode);
});

slPortal.addEventListener("input", () => { state.targetPortalMorph = Number(slPortal.value) / 100; state.portalPulse = 1.0; syncSliders(); });
slDayNight.addEventListener("input", () => {
  state.targetDayNight = Number(slDayNight.value) / 100;
  // Smoothly adapt natural ambient exposure between bright Beijing daylight and glowing night!
  state.ambientStrength = Number((0.68 - state.targetDayNight * 0.44).toFixed(2));
  state.emissiveBoost = Number((0.25 + state.targetDayNight * 1.15).toFixed(2));
  syncSliders();
});
slDepth.addEventListener("input", () => { state.depthScale = Number(slDepth.value) / 100; syncSliders(); });
slLz.addEventListener("input", () => { state.light0Z = Number(slLz.value) / 100; syncSliders(); });
slLint.addEventListener("input", () => { state.light0Intensity = Number(slLint.value) / 100; syncSliders(); });
slShadow.addEventListener("input", () => { state.shadowStrength = Number(slShadow.value) / 100; syncSliders(); });
slEmissive.addEventListener("input", () => { state.emissiveBoost = Number(slEmissive.value) / 100; syncSliders(); });
slAmb.addEventListener("input", () => { state.ambientStrength = Number(slAmb.value) / 100; syncSliders(); });
slEdgecut.addEventListener("input", () => { state.edgeCut = Number(slEdgecut.value) / 100; syncSliders(); });
slPtsize.addEventListener("input", () => { state.pointSize = Number(slPtsize.value) / 10; syncSliders(); });
inpLightColor.addEventListener("input", () => { state.light0Color = hexToRgb(inpLightColor.value); });

document.getElementById("chk-invert-depth").addEventListener("change", (e) => { state.invertDepth = e.target.checked; });
document.getElementById("chk-flip-nx").addEventListener("change", (e) => { state.flipNormalX = e.target.checked; });
document.getElementById("chk-flip-ny").addEventListener("change", (e) => { state.flipNormalY = e.target.checked; });
document.getElementById("chk-orb").addEventListener("change", (e) => { state.showLightOrb = e.target.checked; });
document.getElementById("chk-parallax").addEventListener("change", (e) => {
  state.parallaxEnabled = e.target.checked;
  if (!state.parallaxEnabled) state.targetCamOffset = [0, 0];
});

document.getElementById("geo-color-grid").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  state.geoColorMode = Number(btn.dataset.geocolor);
  document.querySelectorAll("#geo-color-grid .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
});
document.getElementById("compare-mode-row").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  state.compareMode = Number(btn.dataset.cmp);
  document.querySelectorAll("#compare-mode-row .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
});
document.getElementById("compare-layer-grid").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  state.compareLayer = Number(btn.dataset.cmplayer);
  document.querySelectorAll("#compare-layer-grid .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
});

document.getElementById("btn-reset-cam").addEventListener("click", () => {
  state.targetYaw = -0.34; state.targetPitch = 0.1; state.targetDist = 3.15;
});
document.getElementById("btn-merge").addEventListener("click", () => {
  state.mergeActive = true;
  state.mergeStart = performance.now() * 0.001;
  elMergeBanner.classList.add("visible");
  elDualLabels.classList.remove("visible");
});
btnPortalToggle.addEventListener("click", () => {
  if (state.isDayNightScene) {
    state.targetDayNight = state.targetDayNight > 0.5 ? 0.0 : 1.0;
    state.ambientStrength = state.targetDayNight > 0.5 ? 0.24 : 0.68;
    state.emissiveBoost = state.targetDayNight > 0.5 ? 1.40 : 0.25;
  } else {
    state.targetPortalMorph = state.targetPortalMorph > 0.5 ? 0.0 : 1.0;
    state.portalPulse = 1.0;
  }
  syncSliders();
});

document.getElementById("scene-switcher").addEventListener("click", async (e) => {
  const btn = e.target.closest(".scene-tab");
  if (!btn) return;
  const id = btn.dataset.scene;
  if (id === state.activeSceneId) return;
  await loadBuiltInScene(id, true);
});
btnDirector.addEventListener("click", () => {
  state.director = !state.director;
  btnDirector.classList.toggle("active", state.director);
});
btnPanelToggle.addEventListener("click", () => {
  elPanel.classList.toggle("collapsed");
  btnPanelToggle.classList.toggle("active", !elPanel.classList.contains("collapsed"));
});
document.getElementById("btn-lang").addEventListener("click", () => {
  applyLang(state.lang === "zh" ? "en" : "zh");
});

// HD PNG Snapshot
document.getElementById("btn-snapshot").addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = `banana3d-${state.mode}-${Date.now()}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
  showToast(state.lang === "zh" ? "已保存高清 3D 截图！" : "HD 3D snapshot saved!");
});

// Binary .PLY 3D Point Cloud Export
document.getElementById("btn-ply").addEventListener("click", () => {
  const depthSampler = state.portalMorph > 0.5 ? cpuSamplers.depthPortal : cpuSamplers.depthPhys;
  if (!cpuSamplers.photo || !depthSampler) return;
  const blob = exportPointCloudPLY({
    photoSampler: cpuSamplers.photo,
    depthSampler,
    aspect: state.aspect,
    depthScale: state.depthScale,
    edgeCut: state.edgeCut,
    invertDepth: state.invertDepth,
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `banana3d-pointcloud-${Date.now()}.ply`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
  showToast(state.lang === "zh" ? "已导出标准 .PLY 3D 点云（可直接拖进 Blender / MeshLab）！" : "Exported binary .PLY 3D point cloud!");
});

// 60fps Real-Time Video Recorder (MediaRecorder)
let mediaRecorder = null;
let recChunks = [];
const btnRecord = document.getElementById("btn-record");
btnRecord.addEventListener("click", () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }
  if (!canvas.captureStream || typeof MediaRecorder === "undefined") {
    showToast(state.lang === "zh" ? "当前浏览器不支持 Canvas 录屏" : "MediaRecorder not supported in this browser");
    return;
  }
  try {
    const stream = canvas.captureStream(60);
    const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : "video/webm";
    mediaRecorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 12_000_000 });
    recChunks = [];
    mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recChunks.push(e.data); };
    mediaRecorder.onstop = () => {
      btnRecord.classList.remove("recording");
      btnRecord.textContent = I18N[state.lang].btnRecord;
      const blob = new Blob(recChunks, { type: "video/webm" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `banana3d-3d-reel-${Date.now()}.webm`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      showToast(state.lang === "zh" ? "60fps 3D 视频已导出 (.webm)！" : "60fps 3D video saved (.webm)!");
    };
    mediaRecorder.start();
    btnRecord.classList.add("recording");
    btnRecord.textContent = I18N[state.lang].btnRecording;
    showToast(state.lang === "zh" ? "正在 60fps 录制 3D 画面，再次点击停止并保存..." : "Recording 60fps 3D canvas... click again to save.");
  } catch (err) {
    showToast("Record error: " + err.message);
  }
});

// =========================================================================
// Upload Your 3 Maps Studio Modal + Smart Fullscreen Drag & Drop
// =========================================================================
const uploadBackdrop = document.getElementById("upload-backdrop");
const dropOverlay = document.getElementById("drop-overlay");
const btnGenerate3D = document.getElementById("btn-generate-3d");
const pendingSlots = { photo: null, depth: null, normal: null, depth2: null, semantic: null };

function openUploadModal() { uploadBackdrop.classList.add("open"); }
function closeUploadModal() { uploadBackdrop.classList.remove("open"); }

document.getElementById("btn-open-upload").addEventListener("click", openUploadModal);
document.getElementById("btn-close-modal").addEventListener("click", closeUploadModal);
uploadBackdrop.addEventListener("click", (e) => { if (e.target === uploadBackdrop) closeUploadModal(); });

document.getElementById("btn-adv-toggle").addEventListener("click", () => {
  const body = document.getElementById("adv-body");
  body.classList.toggle("open");
});

function setSlotData(slotKey, file, img, badgeText = "") {
  pendingSlots[slotKey] = { file, img };
  const el = document.getElementById(`slot-${slotKey}`);
  if (!el) return;
  el.classList.add("filled");
  const prev = el.querySelector(".slot-preview");
  prev.innerHTML = "";
  const thumb = document.createElement("img");
  thumb.src = img.src;
  prev.appendChild(thumb);
  el.querySelector(".slot-fname").textContent = file.name.length > 22 ? file.name.slice(0, 19) + "..." : file.name;
  el.querySelector(".slot-badge").textContent = badgeText || `${img.naturalWidth}×${img.naturalHeight}`;
  updateGenerateBtn();
}

function clearSlot(slotKey) {
  pendingSlots[slotKey] = null;
  const el = document.getElementById(`slot-${slotKey}`);
  if (!el) return;
  el.classList.remove("filled");
  const prev = el.querySelector(".slot-preview");
  const icons = { photo: "🖼️", depth: "🌈", normal: "🔮", depth2: "✦", semantic: "🎨" };
  prev.innerHTML = `<div class="slot-placeholder"><span class="slot-icon">${icons[slotKey] || "🖼️"}</span><span>${state.lang === "zh" ? "点击选择或拖拽图片" : "Click or drop image"}</span></div>`;
  el.querySelector(".slot-fname").textContent = state.lang === "zh" ? "未选择" : "Empty";
  el.querySelector(".slot-badge").textContent = "";
  el.querySelector("input[type=file]").value = "";
  updateGenerateBtn();
}

function updateGenerateBtn() {
  btnGenerate3D.disabled = !(pendingSlots.photo && pendingSlots.depth);
}

// Per-slot click & drop handlers
document.querySelectorAll(".drop-slot").forEach((slotEl) => {
  const key = slotEl.dataset.slot;
  const input = slotEl.querySelector("input[type=file]");
  const clearBtn = slotEl.querySelector(".slot-clear");

  slotEl.addEventListener("click", (e) => {
    if (e.target === clearBtn) return;
    input.click();
  });
  clearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    clearSlot(key);
  });
  input.addEventListener("change", async () => {
    if (!input.files?.[0]) return;
    const f = input.files[0];
    const img = await loadImageFromFile(f);
    setSlotData(key, f, img);
  });
  slotEl.addEventListener("dragover", (e) => { e.preventDefault(); slotEl.classList.add("dragover"); });
  slotEl.addEventListener("dragleave", () => slotEl.classList.remove("dragover"));
  slotEl.addEventListener("drop", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    slotEl.classList.remove("dragover");
    const files = [...(e.dataTransfer?.files || [])].filter((f) => f.type.startsWith("image/"));
    if (files.length === 1) {
      const img = await loadImageFromFile(files[0]);
      setSlotData(key, files[0], img);
    } else if (files.length > 1) {
      await handleBatchFiles(files);
    }
  });
});

async function handleBatchFiles(files) {
  const imgFiles = [...files].filter((f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp|bmp)$/i.test(f.name));
  if (!imgFiles.length) return;
  openUploadModal();
  const classified = await smartClassifyFiles(imgFiles);
  const labels = { photo: "RGB", depth: "Depth", normal: "Normals", depth2: "Depth #2", semantic: "Mask" };
  let count = 0;
  for (const [slotKey, item] of Object.entries(classified)) {
    if (item) {
      setSlotData(slotKey, item.file, item.img, `✓ ${labels[slotKey]}`);
      count++;
      if (slotKey === "depth2" || slotKey === "semantic") {
        document.getElementById("adv-body").classList.add("open");
      }
    }
  }
  showToast(
    state.lang === "zh"
      ? `已智能识别并分配 ${count} 张通道图！点击「立即融合生成 3D 场景」体验`
      : `Auto-routed ${count} maps! Click "Merge & Launch 3D Scene"`
  );
}

// Batch multi-file button
const inpBatch = document.getElementById("inp-batch-files");
document.getElementById("btn-batch-select").addEventListener("click", () => inpBatch.click());
inpBatch.addEventListener("change", async () => {
  if (inpBatch.files?.length) await handleBatchFiles(inpBatch.files);
  inpBatch.value = "";
});

// Fullscreen drag-and-drop anywhere on page
let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  if ([...(e.dataTransfer?.types || [])].includes("Files")) {
    dragDepth++;
    if (!uploadBackdrop.classList.contains("open")) dropOverlay.classList.add("active");
  }
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropOverlay.classList.remove("active");
});
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropOverlay.classList.remove("active");
  const files = e.dataTransfer?.files;
  if (files?.length) await handleBatchFiles(files);
});

// Copy Nano Banana 3 Prompts
document.querySelectorAll(".prompt-copy-btn[data-prompt]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const key = btn.dataset.prompt;
    try {
      await navigator.clipboard.writeText(PROMPTS[key]);
      btn.classList.add("copied");
      const old = btn.textContent;
      btn.textContent = "✓ 已复制 Prompt!";
      setTimeout(() => { btn.classList.remove("copied"); btn.textContent = old; }, 1600);
    } catch {
      showToast("Copy failed — please allow clipboard access");
    }
  });
});

// Generate 3D Scene from User's Uploaded Maps!
btnGenerate3D.addEventListener("click", async () => {
  if (!pendingSlots.photo || !pendingSlots.depth) return;
  const smooth = document.getElementById("chk-smooth-upload").checked;
  const oldLabel = btnGenerate3D.textContent;
  btnGenerate3D.disabled = true;
  btnGenerate3D.textContent = state.lang === "zh" ? "⏳ 正在融合 16-bit 3D 通道..." : "⏳ Building 16-bit 3D G-Buffer...";

  await new Promise((r) => setTimeout(r, 30)); // let UI paint spinner state
  try {
    const t0 = performance.now();
    const res = buildUserGBuffer({
      photoImg: pendingSlots.photo.img,
      depthImg: pendingSlots.depth.img,
      normalImg: pendingSlots.normal?.img || null,
      depth2Img: pendingSlots.depth2?.img || null,
      semanticImg: pendingSlots.semantic?.img || null,
      smooth,
    });

    for (const [k, cvs] of Object.entries(res.canvases)) {
      const isBitPacked = k === "depthPhys" || k === "depthPortal" || k === "bgDepthPhys" || k === "bgDepthPortal";
      uploadGLTexture(k, cvs, isBitPacked ? gl.NEAREST : gl.LINEAR);
    }
    cpuSamplers.photo = makeCpuSampler(res.canvases.photo, 480);
    cpuSamplers.depthPhys = makeCpuSampler(res.canvases.depthPhys, 480);
    cpuSamplers.depthPortal = makeCpuSampler(res.canvases.depthPortal, 480);
    cpuSamplers.normPhys = makeCpuSampler(res.canvases.normPhys, 320);
    cpuSamplers.normPortal = makeCpuSampler(res.canvases.normPortal, 320);

    state.aspect = res.aspect;
    state.activeSceneId = "custom";
    state.hasDualDepth = res.hasDualDepth;
    state.isDayNightScene = false;
    state.dayNight = state.targetDayNight = 0.0;
    uploadGLTexture("photoAlt", res.canvases.photo, gl.LINEAR);
    state.targetPortalMorph = state.portalMorph = 0.0;
    state.invertDepth = false;
    state.flipNormalX = false;
    state.flipNormalY = false;
    state.sceneName = pendingSlots.photo.file.name.replace(/\.[^.]+$/, "").slice(0, 14);
    syncSliders();

    closeUploadModal();
    setMode("relight");
    // Play signature 3D G-Buffer Card Merge intro with the USER'S OWN 3 MAPS!
    state.mergeActive = true;
    state.mergeStart = performance.now() * 0.001;
    elMergeBanner.classList.add("visible");

    const ms = Math.round(performance.now() - t0);
    const fmtMap = { turbo: "Google Turbo", grayscale: "Grayscale", colormap: "Colormap" };
    showToast(
      state.lang === "zh"
        ? `✨ ${ms}ms 生成完成！深度解码: ${fmtMap[res.depthFormat]} · 法线: ${res.normSource === "uploaded" ? "用户上传" : "深度推算"}`
        : `✨ Built in ${ms}ms! Depth: ${fmtMap[res.depthFormat]} · Normals: ${res.normSource}`,
      4200
    );
  } catch (err) {
    console.error(err);
    showToast("Error: " + err.message, 4000);
  } finally {
    btnGenerate3D.disabled = false;
    btnGenerate3D.textContent = oldLabel;
  }
});

// Load Built-In 3D Flagship Scenes ("hk" | "soho")
async function loadBuiltInScene(sceneId = "hk", playMerge = true) {
  const isSoho = sceneId === "soho";
  const assetMap = isSoho ? SOHO_ASSETS : DEMO_ASSETS;
  const entries = Object.entries(assetMap);
  const loaded = await Promise.all(entries.map(async ([k, url]) => [k, await loadImage(url)]));
  for (const [k, img] of loaded) {
    const isBitPacked = k === "depthPhys" || k === "depthPortal" || k === "bgDepthPhys" || k === "bgDepthPortal";
    uploadGLTexture(k, img, isBitPacked ? gl.NEAREST : gl.LINEAR);
    if (k === "photo" || k === "photoAlt" || k === "depthPhys" || k === "depthPortal" || k === "normPhys" || k === "normPortal") {
      cpuSamplers[k] = makeCpuSampler(img, k.startsWith("photo") || k.startsWith("depth") ? 480 : 320);
    }
  }
  state.activeSceneId = sceneId;
  state.aspect = isSoho ? 816 / 1200 : 16 / 9;
  state.hasDualDepth = !isSoho;
  state.isDayNightScene = isSoho;
  state.sceneName = isSoho ? "望京 SOHO · 昼夜" : "HK × GTA VI";
  state.invertDepth = false;
  state.flipNormalX = false;
  state.flipNormalY = false;
  state.targetPortalMorph = state.portalMorph = 0.0;

  if (isSoho) {
    state.dayNight = state.targetDayNight = 0.72; // Start at dramatic blue-hour/dusk transition!
    applyPreset("golden");
    state.light0Color = [1.0, 0.82, 0.56];
    state.light0Intensity = 2.15;
    state.light0Radius = 1.25;
    state.light0Z = 0.76;
    state.ambientStrength = 0.34;
    state.emissiveBoost = 1.15;
    state.targetLight0Uv = state.light0Uv = [0.68, 0.34];
    state.targetYaw = state.orbitYaw = -0.28;
    state.targetPitch = state.orbitPitch = 0.06;
    state.targetDist = state.orbitDist = 3.55;
  } else {
    state.dayNight = state.targetDayNight = 0.0;
    applyPreset("torch");
    state.targetYaw = state.orbitYaw = -0.34;
    state.targetPitch = state.orbitPitch = 0.1;
    state.targetDist = state.orbitDist = 3.15;
  }

  syncSliders();
  updateTelemetry(0.5, 0.5);
  if (playMerge) {
    state.mergeActive = true;
    state.mergeStart = performance.now() * 0.001;
    elMergeBanner.classList.add("visible");
  }
}

document.getElementById("btn-load-demo").addEventListener("click", async () => {
  closeUploadModal();
  await loadBuiltInScene("hk", true);
  showToast(state.lang === "zh" ? "已恢复内置香港 × GTA VI 3D 示范场景" : "Loaded HK × GTA VI 3D demo");
});

// =========================================================================
// Pointer, Orbit, Pin-Light & Telemetry
// =========================================================================
let isDragging = false;
let lastX = 0, lastY = 0;

function getImageViewportRect() {
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;
  const imgAspect = state.aspect;
  const viewAspect = cw / ch;
  let w, h, x, y;
  if (viewAspect > imgAspect) {
    h = ch; w = h * imgAspect; x = (cw - w) * 0.5; y = 0;
  } else {
    w = cw; h = w / imgAspect; x = 0; y = (ch - h) * 0.5;
  }
  return { x, y, w, h };
}

canvas.addEventListener("dblclick", () => {
  const is3D = state.mode === "mesh" || state.mode === "cloud" || state.mode === "dualcloud";
  if (is3D) return;
  state.lightPinned = !state.lightPinned;
  showToast(
    state.lightPinned
      ? (state.lang === "zh" ? "📌 已锁定 3D 光源位置（再次双击解锁）" : "📌 3D light pinned (double-click to unlock)")
      : (state.lang === "zh" ? "🔓 已解锁 3D 光源跟随鼠标" : "🔓 3D light following cursor")
  );
});

canvas.addEventListener("pointerdown", (e) => {
  isDragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
  canvas.setPointerCapture(e.pointerId);
  if (state.mergeActive) {
    state.mergeActive = false;
    elMergeBanner.classList.remove("visible");
  }
});
canvas.addEventListener("pointerup", () => { isDragging = false; });

canvas.addEventListener("pointermove", (e) => {
  const rect = getImageViewportRect();
  const u = Math.max(0, Math.min(1, (e.clientX - rect.x) / Math.max(rect.w, 1)));
  const v = Math.max(0, Math.min(1, (e.clientY - rect.y) / Math.max(rect.h, 1)));
  state.mouseUv = [u, v];

  const is3D = state.mode === "mesh" || state.mode === "cloud" || state.mode === "dualcloud";
  if (is3D) {
    if (isDragging) {
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      state.targetYaw = Math.max(-1.3, Math.min(1.3, state.targetYaw + dx * 0.0062));
      state.targetPitch = Math.max(-0.85, Math.min(0.85, state.targetPitch + dy * 0.0052));
      lastX = e.clientX;
      lastY = e.clientY;
    }
  } else {
    if (state.compareMode === 1 && isDragging) {
      state.splitX = u;
    } else if (!state.director) {
      if (!state.lightPinned) state.targetLight0Uv = [u, v];
      if (state.parallaxEnabled) state.targetCamOffset = [(u - 0.5) * 2.0, (v - 0.5) * 2.0];
    }
  }
  updateTelemetry(u, v);
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const is3D = state.mode === "mesh" || state.mode === "cloud" || state.mode === "dualcloud";
  if (is3D) {
    state.targetDist = Math.max(1.4, Math.min(6.4, state.targetDist + e.deltaY * 0.0025));
  } else {
    state.light0Z = Math.max(0.15, Math.min(1.35, state.light0Z - e.deltaY * 0.0007));
    syncSliders();
  }
}, { passive: false });

// Normal Hemisphere Telemetry Widget
const normSphere = document.getElementById("normal-sphere").getContext("2d");
function drawNormalSphere(nx, ny, nz) {
  const ctx = normSphere, s = 68, r = 30, cx = 34, cy = 34;
  ctx.clearRect(0, 0, s, s);
  const grad = ctx.createRadialGradient(cx + nx * 16, cy - ny * 16, 3, cx, cy, r);
  const cr = Math.round((1 + nx) * 0.5 * 255);
  const cg = Math.round((1 + ny) * 0.5 * 255);
  const cb = Math.round((1 + nz) * 0.5 * 255);
  grad.addColorStop(0, "#ffffff");
  grad.addColorStop(0.35, `rgb(${cr},${cg},${cb})`);
  grad.addColorStop(1, "rgb(18,22,36)");
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.fillStyle = grad; ctx.fill();
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + nx * 24, cy - ny * 24);
  ctx.strokeStyle = "rgba(255,255,255,0.92)"; ctx.lineWidth = 2.2; ctx.stroke();
  ctx.beginPath(); ctx.arc(cx + nx * 24, cy - ny * 24, 3.2, 0, Math.PI * 2);
  ctx.fillStyle = "#38bdf8"; ctx.fill();
}

function updateTelemetry(u, v) {
  const ds = state.portalMorph > 0.5 ? cpuSamplers.depthPortal : cpuSamplers.depthPhys;
  const ns = state.portalMorph > 0.5 ? cpuSamplers.normPortal : cpuSamplers.normPhys;
  if (!ds || !ns) return;
  const x = Math.min(ds.w - 1, Math.max(0, Math.floor(u * ds.w)));
  const y = Math.min(ds.h - 1, Math.max(0, Math.floor(v * ds.h)));
  const di = (y * ds.w + x) * 4;
  let depth = (ds.data[di] * 256 + ds.data[di + 1]) / 65535;
  if (state.invertDepth) depth = 1 - depth;

  const nx0 = Math.min(ns.w - 1, Math.max(0, Math.floor(u * ns.w)));
  const ny0 = Math.min(ns.h - 1, Math.max(0, Math.floor(v * ns.h)));
  const ni = (ny0 * ns.w + nx0) * 4;
  let nx = ((ns.data[ni] / 255) * 2 - 1) * (state.flipNormalX ? -1 : 1);
  let ny = ((ns.data[ni + 1] / 255) * 2 - 1) * (state.flipNormalY ? -1 : 1);
  let nz = Math.max(0.08, (ns.data[ni + 2] / 255) * 2 - 1);
  const inv = 1 / Math.hypot(nx, ny, nz);
  nx *= inv; ny *= inv; nz *= inv;

  document.getElementById("tele-depth").textContent = `${depth.toFixed(3)} (${(1.8 + (1 - depth) * 14.2).toFixed(1)}m)`;
  document.getElementById("tele-norm").textContent = `(${nx.toFixed(2)}, ${ny.toFixed(2)}, ${nz.toFixed(2)})`;
  drawNormalSphere(nx, ny, nz);
}

// =========================================================================
// WebGL2 Render Pipeline
// =========================================================================
function bindAllTextures(prog) {
  const units = [
    ["uPhoto", textures.photo],
    ["uPhotoAlt", textures.photoAlt || textures.photo],
    ["uDepthPhys", textures.depthPhys],
    ["uDepthPortal", textures.depthPortal],
    ["uNormPhys", textures.normPhys],
    ["uNormPortal", textures.normPortal],
    ["uPbrMask", textures.pbrMask],
    ["uSemVis", textures.semVis],
    ["uTurboPhys", textures.turboPhys],
    ["uTurboPortal", textures.turboPortal],
    ["uBgPhotoPhys", textures.bgPhotoPhys || textures.photo],
    ["uBgPhotoPortal", textures.bgPhotoPortal || textures.photoAlt || textures.photo],
    ["uBgDepthPhys", textures.bgDepthPhys || textures.depthPhys],
    ["uBgDepthPortal", textures.bgDepthPortal || textures.depthPortal],
  ];
  units.forEach(([name, tex], i) => {
    if (prog.u[name] !== undefined && tex) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(prog.u[name], i);
    }
  });
}

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.floor(window.innerWidth * dpr);
  const h = Math.floor(window.innerHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    document.getElementById("tele-res").textContent = `${w}×${h}`;
  }
}

function renderRelight25D(t, viewModeOverride = null) {
  const cw = canvas.width, ch = canvas.height;
  const imgAspect = state.aspect;
  const viewAspect = cw / ch;
  let vw = cw, vh = ch, vx = 0, vy = 0;
  if (viewAspect > imgAspect) {
    vh = ch; vw = Math.round(vh * imgAspect); vx = Math.round((cw - vw) * 0.5);
  } else {
    vw = cw; vh = Math.round(vw / imgAspect); vy = Math.round((ch - vh) * 0.5);
  }

  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.BLEND);
  gl.viewport(0, 0, cw, ch);
  gl.clearColor(0.025, 0.032, 0.055, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT);

  gl.viewport(vx, vy, vw, vh);
  gl.useProgram(progRelight.program);
  bindAllTextures(progRelight);

  const u = progRelight.u;
  gl.uniform2f(u.uResolution, vw, vh);
  gl.uniform1f(u.uAspect, state.aspect);
  gl.uniform1f(u.uTime, t);
  gl.uniform1f(u.uPortalMorph, state.hasDualDepth ? state.portalMorph : 0.0);
  gl.uniform1f(u.uDayNight, state.isDayNightScene ? state.dayNight : 0.0);
  gl.uniform1f(u.uIsDayNightScene, state.isDayNightScene ? 1.0 : 0.0);
  gl.uniform1f(u.uParallaxStrength, state.parallaxEnabled ? state.depthScale : 0.0);
  gl.uniform2f(u.uCamOffset, state.camOffset[0], state.camOffset[1]);
  gl.uniform1f(u.uZoom, 1.0);
  gl.uniform1f(u.uFlipNormalX, state.flipNormalX ? -1.0 : 1.0);
  gl.uniform1f(u.uFlipNormalY, state.flipNormalY ? -1.0 : 1.0);
  gl.uniform1f(u.uInvertDepth, state.invertDepth ? 1.0 : 0.0);

  let l1x = state.light1Pos[0], l1y = state.light1Pos[1], l1z = state.light1Pos[2];
  if (state.preset === "cyber" || state.preset === "vice") {
    l1x = 0.5 + Math.sin(t * 0.7) * 0.36;
    l1y = 0.52 + Math.cos(t * 0.5) * 0.16;
  }

  gl.uniform3f(u.uLight0Pos, state.light0Uv[0], state.light0Uv[1], state.light0Z);
  gl.uniform3fv(u.uLight0Color, state.light0Color);
  gl.uniform1f(u.uLight0Intensity, state.light0Intensity);
  gl.uniform1f(u.uLight0Radius, state.light0Radius);

  gl.uniform3f(u.uLight1Pos, l1x, l1y, l1z);
  gl.uniform3fv(u.uLight1Color, state.light1Color);
  gl.uniform1f(u.uLight1Intensity, state.light1Intensity);

  gl.uniform3fv(u.uLight2Pos, state.light2Pos);
  gl.uniform3fv(u.uLight2Color, state.light2Color);
  gl.uniform1f(u.uLight2Intensity, state.light2Intensity);

  gl.uniform3fv(u.uAmbientColor, state.ambientColor);
  gl.uniform1f(u.uAmbientStrength, state.ambientStrength);
  gl.uniform1f(u.uShadowStrength, state.shadowStrength);
  gl.uniform1f(u.uEmissiveBoost, state.emissiveBoost);
  gl.uniform1f(u.uSpecularBoost, state.specularBoost);
  gl.uniform1f(u.uAoStrength, state.aoStrength);
  gl.uniform1f(u.uExposure, state.exposure);
  gl.uniform1f(u.uShowLightOrb, state.showLightOrb ? 1.0 : 0.0);

  let viewMode = 0;
  if (viewModeOverride !== null) viewMode = viewModeOverride;
  else if (state.mode === "depth") viewMode = 2;
  else if (state.mode === "normals") viewMode = 3;
  else if (state.mode === "semantic") viewMode = 4;

  gl.uniform1i(u.uViewMode, viewMode);
  gl.uniform1i(u.uCompareMode, state.compareMode);
  gl.uniform1i(u.uCompareLayer, state.compareLayer);
  gl.uniform1f(u.uSplitX, state.splitX);
  gl.uniform2f(u.uMouseUv, state.mouseUv[0], state.mouseUv[1]);
  gl.uniform1f(u.uPortalPulse, state.portalPulse);

  gl.bindVertexArray(emptyVao);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function buildOrbitMvp(aspect) {
  const proj = mat4Perspective((46 * Math.PI) / 180, aspect, 0.1, 40.0);
  const ex = Math.sin(state.orbitYaw) * Math.cos(state.orbitPitch) * state.orbitDist;
  const ey = Math.sin(state.orbitPitch) * state.orbitDist;
  const ez = Math.cos(state.orbitYaw) * Math.cos(state.orbitPitch) * state.orbitDist;
  return mat4Multiply(proj, mat4LookAt([ex, ey, ez], state.orbitTarget, [0, 1, 0]));
}

function render3DScene(t, mode) {
  const cw = canvas.width, ch = canvas.height;
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LESS);
  gl.viewport(0, 0, cw, ch);
  gl.clearColor(0.028, 0.036, 0.062, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const light3D = [
    (state.light0Uv[0] - 0.5) * 3.6,
    (0.5 - state.light0Uv[1]) * 2.2,
    (state.light0Z - 0.35) * 2.6,
  ];

  if (mode === "mesh") {
    gl.disable(gl.BLEND);
    gl.useProgram(progMesh.program);
    bindAllTextures(progMesh);
    const u = progMesh.u;
    gl.uniformMatrix4fv(u.uMvp, false, buildOrbitMvp(cw / ch));
    gl.uniform1f(u.uAspect, state.aspect);
    gl.uniform1f(u.uPortalMorph, state.hasDualDepth ? state.portalMorph : 0.0);
    gl.uniform1f(u.uDayNight, state.isDayNightScene ? state.dayNight : 0.0);
    gl.uniform1f(u.uIsDayNightScene, state.isDayNightScene ? 1.0 : 0.0);
    gl.uniform1f(u.uDepthScale, state.depthScale);
    gl.uniform1f(u.uEdgeCut, state.edgeCut);
    gl.uniform1f(u.uFlipNormalX, state.flipNormalX ? -1.0 : 1.0);
    gl.uniform1f(u.uFlipNormalY, state.flipNormalY ? -1.0 : 1.0);
    gl.uniform1f(u.uInvertDepth, state.invertDepth ? 1.0 : 0.0);
    gl.uniform1i(u.uColorMode, state.geoColorMode);
    gl.uniform3fv(u.uLightPos3D, light3D);
    gl.uniform3fv(u.uLightColor, state.light0Color);
    gl.uniform1f(u.uLightIntensity, state.light0Intensity * 0.9);
    gl.uniform1f(u.uAmbient, Math.max(0.22, state.ambientStrength));
    gl.uniform1f(u.uEmissiveBoost, state.emissiveBoost);
    gl.uniform1f(u.uTime, t);
    gl.uniform1f(u.uScanline, state.scanline);
    gl.bindVertexArray(meshGeo.vao);

    // Pass 1: Continuous LDI Background-Inpainted Backplate (ZERO black disocclusion holes!)
    gl.uniform1f(u.uIsBackplate, 1.0);
    gl.drawElements(gl.TRIANGLES, meshGeo.indexCount, gl.UNSIGNED_INT, 0);

    // Pass 2: Razor-Sharp Cliff-Cut Foreground 3D Relief Mesh
    gl.uniform1f(u.uIsBackplate, 0.0);
    gl.drawElements(gl.TRIANGLES, meshGeo.indexCount, gl.UNSIGNED_INT, 0);
    return;
  }

  // Strictly OPAQUE depth-tested circular splats (ZERO dark alpha-depth-buffer halo speckles!)
  gl.disable(gl.BLEND);
  const drawCloudViewport = (vx, vy, vw, vh, morphVal, colorModeOverride = null, dayNightOverride = null) => {
    gl.viewport(vx, vy, vw, vh);
    const mvp = buildOrbitMvp(vw / vh);
    const colMode = colorModeOverride !== null ? colorModeOverride : state.geoColorMode;
    const dnVal = dayNightOverride !== null ? dayNightOverride : (state.isDayNightScene ? state.dayNight : 0.0);

    // Pass 1: Subtle LDI Background-Inpainted Backplate behind point cloud
    gl.useProgram(progMesh.program);
    bindAllTextures(progMesh);
    const um = progMesh.u;
    gl.uniformMatrix4fv(um.uMvp, false, mvp);
    gl.uniform1f(um.uAspect, state.aspect);
    gl.uniform1f(um.uPortalMorph, morphVal);
    gl.uniform1f(um.uDayNight, dnVal);
    gl.uniform1f(um.uIsDayNightScene, state.isDayNightScene ? 1.0 : 0.0);
    gl.uniform1f(um.uDepthScale, state.depthScale);
    gl.uniform1f(um.uEdgeCut, 0.0);
    gl.uniform1f(um.uFlipNormalX, state.flipNormalX ? -1.0 : 1.0);
    gl.uniform1f(um.uFlipNormalY, state.flipNormalY ? -1.0 : 1.0);
    gl.uniform1f(um.uInvertDepth, state.invertDepth ? 1.0 : 0.0);
    gl.uniform1f(um.uIsBackplate, 1.0);
    gl.uniform1i(um.uColorMode, colMode);
    gl.uniform3fv(um.uLightPos3D, light3D);
    gl.uniform3fv(um.uLightColor, state.light0Color);
    gl.uniform1f(um.uLightIntensity, state.light0Intensity * 0.72);
    gl.uniform1f(um.uAmbient, Math.max(0.24, state.ambientStrength * 0.85));
    gl.uniform1f(um.uEmissiveBoost, state.emissiveBoost * 0.75);
    gl.uniform1f(um.uTime, t);
    gl.uniform1f(um.uScanline, 0.0);
    gl.bindVertexArray(meshGeo.vao);
    gl.drawElements(gl.TRIANGLES, meshGeo.indexCount, gl.UNSIGNED_INT, 0);

    // Pass 2: 331,776 Crisp Opaque Circular 3D Point Cloud Splats
    gl.useProgram(progCloud.program);
    bindAllTextures(progCloud);
    const u = progCloud.u;
    gl.uniformMatrix4fv(u.uMvp, false, mvp);
    gl.uniform1f(u.uAspect, state.aspect);
    gl.uniform1f(u.uPortalMorph, morphVal);
    gl.uniform1f(u.uDayNight, dnVal);
    gl.uniform1f(u.uIsDayNightScene, state.isDayNightScene ? 1.0 : 0.0);
    gl.uniform1f(u.uDepthScale, state.depthScale);
    gl.uniform1f(u.uPointSize, state.pointSize);
    gl.uniform1f(u.uEdgeCut, state.edgeCut);
    gl.uniform1f(u.uFlipNormalX, state.flipNormalX ? -1.0 : 1.0);
    gl.uniform1f(u.uFlipNormalY, state.flipNormalY ? -1.0 : 1.0);
    gl.uniform1f(u.uInvertDepth, state.invertDepth ? 1.0 : 0.0);
    gl.uniform1i(u.uColorMode, colMode);
    gl.uniform3fv(u.uLightPos3D, light3D);
    gl.uniform3fv(u.uLightColor, state.light0Color);
    gl.uniform1f(u.uLightIntensity, state.light0Intensity * 0.85);
    gl.uniform1f(u.uAmbient, Math.max(0.28, state.ambientStrength));
    gl.uniform1f(u.uEmissiveBoost, state.emissiveBoost);
    gl.bindVertexArray(cloudGeo.vao);
    gl.drawArrays(gl.POINTS, 0, cloudGeo.vertexCount);
  };

  if (mode === "dualcloud") {
    const half = Math.floor(cw * 0.5);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, 0, half - 1, ch);
    if (state.isDayNightScene) {
      drawCloudViewport(0, 0, half - 1, ch, 0.0, 1, 0.0); // Daytime Wangjing SOHO!
    } else {
      drawCloudViewport(0, 0, half - 1, ch, 0.0, state.hasDualDepth ? null : 1);
    }
    gl.scissor(half + 1, 0, cw - half - 1, ch);
    if (state.isDayNightScene) {
      drawCloudViewport(half + 1, 0, cw - half - 1, ch, 0.0, 1, 1.0); // Nighttime Wangjing SOHO!
    } else {
      drawCloudViewport(half + 1, 0, cw - half - 1, ch, state.hasDualDepth ? 1.0 : 0.0, state.hasDualDepth ? null : 3);
    }
    gl.disable(gl.SCISSOR_TEST);
  } else {
    drawCloudViewport(0, 0, cw, ch, state.hasDualDepth ? state.portalMorph : 0.0);
  }
}

function renderMergeIntro(t) {
  const elapsed = t - state.mergeStart;
  const p = Math.max(0, Math.min(1, elapsed / state.mergeDuration));
  if (p >= 1.0) {
    state.mergeActive = false;
    elMergeBanner.classList.remove("visible");
    return false;
  }

  const mergeT = p < 0.48 ? 0 : Math.pow((p - 0.48) / 0.52, 2.2);
  const easeOut = 1 - Math.pow(1 - Math.min(1, p / 0.35), 3);

  if (mergeT > 0.72) {
    renderRelight25D(t, 0);
  } else {
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.022, 0.025, 0.042, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.disable(gl.DEPTH_TEST);
  gl.viewport(0, 0, canvas.width, canvas.height);

  const viewAspect = canvas.width / canvas.height;
  const proj = mat4Perspective((40 * Math.PI) / 180, viewAspect, 0.1, 30.0);
  const view = mat4LookAt([0, 0, 5.2 - mergeT * 2.1], [0, 0, 0], [0, 1, 0]);
  const vp = mat4Multiply(proj, view);

  const cardHalfW = state.aspect >= 1 ? Math.min(state.aspect, 1.85) : 1.0;
  const cardHalfH = state.aspect >= 1 ? 1.0 : Math.min(1 / Math.max(state.aspect, 0.45), 1.5);
  const gap = Math.min(1.55, cardHalfW * 0.92);

  const cards = state.isDayNightScene
    ? [
        { tex: textures.photo, offset: -gap, z: -0.36, border: [0.35, 0.82, 1.0] },
        { tex: textures.photoAlt, offset: -gap * 0.34, z: -0.12, border: [1.0, 0.72, 0.25] },
        { tex: textures.turboPhys, offset: gap * 0.34, z: 0.12, border: [0.22, 0.92, 0.88] },
        { tex: textures.normPhys, offset: gap, z: 0.36, border: [0.68, 0.45, 1.0] },
      ]
    : [
        { tex: textures.photo, offset: -gap, z: -0.36, border: [0.85, 0.9, 1.0] },
        { tex: state.hasDualDepth ? textures.turboPortal : textures.turboPhys, offset: -gap * 0.34, z: -0.12, border: [0.22, 0.88, 1.0] },
        { tex: textures.normPhys, offset: gap * 0.34, z: 0.12, border: [0.68, 0.45, 1.0] },
        { tex: textures.semVis, offset: gap, z: 0.36, border: [1.0, 0.28, 0.58] },
      ];

  gl.useProgram(progCard.program);
  gl.bindVertexArray(cardVao);
  gl.uniform2f(progCard.u.uCardHalfSize, cardHalfW, cardHalfH);
  gl.uniform1f(progCard.u.uAspect, state.aspect);

  const cardAlpha = (1 - Math.max(0, (mergeT - 0.65) / 0.35)) * easeOut;
  const tiltY = (-0.28 + Math.sin(t * 1.1) * 0.05) * (1 - mergeT);
  const tiltX = 0.07 * (1 - mergeT);

  for (const c of cards) {
    const spread = 1 - mergeT;
    const sc = (state.aspect < 1 ? 0.44 : 0.56) + mergeT * 0.44;
    let model = mat4Translate(c.offset * spread * easeOut, -0.06 * spread, c.z * spread);
    model = mat4Multiply(model, mat4RotateY(tiltY));
    model = mat4Multiply(model, mat4RotateX(tiltX));
    model = mat4Multiply(model, mat4Scale(sc, sc, 1));
    gl.uniformMatrix4fv(progCard.u.uMvp, false, mat4Multiply(vp, model));
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, c.tex);
    gl.uniform1i(progCard.u.uTex, 0);
    gl.uniform1f(progCard.u.uAlpha, cardAlpha * 0.96);
    gl.uniform3fv(progCard.u.uBorderColor, c.border);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
  return true;
}

// =========================================================================
// Main Loop
// =========================================================================
let fpsFrames = 0;
let fpsLast = performance.now();

function tick(nowMs) {
  resize();
  const t = nowMs * 0.001;

  state.portalMorph += (state.targetPortalMorph - state.portalMorph) * 0.085;
  state.dayNight += (state.targetDayNight - state.dayNight) * 0.075;
  state.portalPulse *= 0.94;
  state.light0Uv[0] += (state.targetLight0Uv[0] - state.light0Uv[0]) * 0.14;
  state.light0Uv[1] += (state.targetLight0Uv[1] - state.light0Uv[1]) * 0.14;
  state.camOffset[0] += (state.targetCamOffset[0] - state.camOffset[0]) * 0.08;
  state.camOffset[1] += (state.targetCamOffset[1] - state.camOffset[1]) * 0.08;
  state.orbitYaw += (state.targetYaw - state.orbitYaw) * 0.1;
  state.orbitPitch += (state.targetPitch - state.orbitPitch) * 0.1;
  state.orbitDist += (state.targetDist - state.orbitDist) * 0.1;

  if (state.director && !state.mergeActive) {
    state.targetLight0Uv = [0.5 + Math.sin(t * 0.75) * 0.34, 0.52 + Math.cos(t * 0.55) * 0.22];
    state.targetCamOffset = [Math.sin(t * 0.52) * 0.85, Math.cos(t * 0.42) * 0.45];
    state.targetYaw = Math.sin(t * 0.45) * 0.46;
    state.targetPitch = 0.06 + Math.sin(t * 0.31) * 0.1;
    if (state.hasDualDepth) {
      state.targetPortalMorph = 0.5 + 0.5 * Math.sin(t * 0.45 - 1.2) > 0.55 ? 1.0 : 0.0;
      btnPortalToggle.classList.toggle("active", state.targetPortalMorph > 0.5);
    }
    if (state.isDayNightScene) {
      // Smooth 24-hour 3D timelapse: Sunlit Day -> Golden Dusk -> Glowing Night -> Day!
      const dn = 0.5 + 0.5 * Math.sin(t * 0.36 - 0.8);
      state.targetDayNight = dn;
      state.ambientStrength = 0.68 - dn * 0.44;
      state.emissiveBoost = 0.25 + dn * 1.15;
    }
  }

  if (state.mergeActive) {
    if (!renderMergeIntro(t)) renderRelight25D(t);
  } else if (state.mode === "mesh" || state.mode === "cloud" || state.mode === "dualcloud") {
    render3DScene(t, state.mode);
  } else {
    renderRelight25D(t);
  }

  fpsFrames++;
  if (nowMs - fpsLast >= 500) {
    const fps = Math.max(1, Math.round((fpsFrames * 1000) / (nowMs - fpsLast)));
    document.getElementById("tele-fps").textContent = String(fps);
    fpsFrames = 0;
    fpsLast = nowMs;
  }
  requestAnimationFrame(tick);
}

// =========================================================================
// Boot
// =========================================================================
async function init() {
  applyLang("zh");
  const startScene = new URLSearchParams(location.search).get("scene") === "soho" ? "soho" : "hk";
  await loadBuiltInScene(startScene, true);
  elLoader.classList.add("done");

  window.__STUDIO__ = {
    state,
    setMode,
    applyPreset,
    syncSliders,
    loadBuiltInScene,
    openUploadModal,
    closeUploadModal,
    applyLang,
    skipMerge: () => {
      state.mergeActive = false;
      elMergeBanner.style.transition = "none";
      elMergeBanner.classList.remove("visible");
      requestAnimationFrame(() => { elMergeBanner.style.transition = ""; });
    },
    playMergeAt: (progress) => {
      state.mergeActive = true;
      state.mergeStart = performance.now() * 0.001 - progress * state.mergeDuration;
      elMergeBanner.classList.add("visible");
    },
  };
  requestAnimationFrame(tick);
}

init().catch((err) => {
  console.error(err);
  document.getElementById("loader-text").textContent = "Initialization failed: " + err.message;
});
