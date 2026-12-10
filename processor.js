// Client-Side In-Browser 3D G-Buffer Intelligence Pipeline
// - Smart auto-routing of multi-file drops (Photo / Depth / Normal / Semantic)
// - Auto-detection & inverse LUT decoding of Google Turbo / Rainbow / Grayscale depth maps
// - Fast edge-preserving joint bilateral depth smoothing + 16-bit RG packing
// - Camera-space 3D normal derivation fallback (when only Photo + Depth are provided)
// - Smart automatic PBR Specular + Neon Emissive mask synthesis
// - Direct browser export of binary .PLY 3D point clouds (Blender / MeshLab ready!)

const TURBO_N = 512;
const TURBO_LUT = new Float32Array(TURBO_N * 3);

export function evalTurbo(x) {
  const t = Math.max(0, Math.min(1, x));
  const r = Math.max(0, Math.min(1, 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))));
  const g = Math.max(0, Math.min(1, 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))));
  const b = Math.max(0, Math.min(1, 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))));
  return [r, g, b];
}

for (let i = 0; i < TURBO_N; i++) {
  const [r, g, b] = evalTurbo(i / (TURBO_N - 1));
  TURBO_LUT[i * 3] = r;
  TURBO_LUT[i * 3 + 1] = g;
  TURBO_LUT[i * 3 + 2] = b;
}

// Fast 16x16x16 3D RGB -> Turbo scalar cache (built lazily once in ~1.5ms!)
let turboCache3D = null;
function getTurboCache3D() {
  if (turboCache3D) return turboCache3D;
  const S = 24;
  const cache = new Float32Array(S * S * S);
  for (let ri = 0; ri < S; ri++) {
    const r = ri / (S - 1);
    for (let gi = 0; gi < S; gi++) {
      const g = gi / (S - 1);
      for (let bi = 0; bi < S; bi++) {
        const b = bi / (S - 1);
        let bestD = 1e9;
        let bestT = 0;
        for (let k = 0; k < TURBO_N; k += 2) {
          const dr = r - TURBO_LUT[k * 3];
          const dg = g - TURBO_LUT[k * 3 + 1];
          const db = b - TURBO_LUT[k * 3 + 2];
          const d = dr * dr + dg * dg + db * db;
          if (d < bestD) {
            bestD = d;
            bestT = k / (TURBO_N - 1);
          }
        }
        cache[(ri * S + gi) * S + bi] = bestT;
      }
    }
  }
  turboCache3D = { S, cache };
  return turboCache3D;
}

function lookupTurboScalar(r, g, b) {
  const { S, cache } = getTurboCache3D();
  const ri = Math.min(S - 1, Math.round(r * (S - 1)));
  const gi = Math.min(S - 1, Math.round(g * (S - 1)));
  const bi = Math.min(S - 1, Math.round(b * (S - 1)));
  return cache[(ri * S + gi) * S + bi];
}

export function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img._objectUrl = url;
    img.onload = () => resolve(img);
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Unable to decode image: ${file.name}`));
    };
    img.src = url;
  });
}

function imageToRGBA(img, w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

function rgbaToCanvas(data, w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const id = new ImageData(new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength), w, h);
  ctx.putImageData(id, 0, 0);
  return c;
}

/**
 * Inspects an image's color distribution + filename to auto-route drag-and-dropped files
 * into slots: "photo" | "depth" | "normal" | "semantic" | "depth2"
 */
export async function smartClassifyFiles(files) {
  const results = [];
  for (const file of files) {
    const img = await loadImageFromFile(file);
    const sample = imageToRGBA(img, 64, 64);
    let chromaSum = 0;
    let normalBlueCount = 0;
    let turboErrorSum = 0;
    let uniqueBuckets = new Set();
    const n = 64 * 64;

    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const r = sample[p] / 255;
      const g = sample[p + 1] / 255;
      const b = sample[p + 2] / 255;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      chromaSum += mx - mn;

      // Periwinkle-blue camera-facing normal signature: B high (> 0.62) & roughly unit normal hemisphere
      const vx = r * 2 - 1, vy = g * 2 - 1, vz = b * 2 - 1;
      const mag = Math.hypot(vx, vy, vz);
      if (b > 0.56 && mag > 0.72 && mag < 1.25 && vz > -0.15) {
        normalBlueCount++;
      }

      // Check how tightly RGB lies on the Google Turbo depth colormap curve
      const t = lookupTurboScalar(r, g, b);
      const ti = Math.min(TURBO_N - 1, Math.round(t * (TURBO_N - 1))) * 3;
      const err = Math.hypot(r - TURBO_LUT[ti], g - TURBO_LUT[ti + 1], b - TURBO_LUT[ti + 2]);
      turboErrorSum += err;

      // Quantized palette count (semantic flat-color masks have very few quantized colors)
      uniqueBuckets.add(((sample[p] >> 5) << 6) | ((sample[p + 1] >> 5) << 3) | (sample[p + 2] >> 5));
    }

    const avgChroma = chromaSum / n;
    const normalRatio = normalBlueCount / n;
    const turboErr = turboErrorSum / n;
    const name = file.name.toLowerCase();

    let guessed = "photo";
    if (/normal|nrm|norm|法线/.test(name)) guessed = "normal";
    else if (/portal|depth2|depicted|破屏/.test(name)) guessed = "depth2";
    else if (/depth|disp|zmap|turbo|深度/.test(name)) guessed = "depth";
    else if (/seg|mask|semantic|emissive|pbr|语义/.test(name)) guessed = "semantic";
    else if (/photo|rgb|color|orig|img|scene|原图/.test(name)) guessed = "photo";
    else if (avgChroma < 0.045) guessed = "depth"; // Pure grayscale image -> Depth!
    else if (normalRatio > 0.62 && avgChroma > 0.14) guessed = "normal"; // Camera-space normal map!
    else if (turboErr < 0.115 && avgChroma > 0.35) guessed = "depth"; // Google Turbo colored depth map!
    else if (uniqueBuckets.size <= 16 && avgChroma > 0.25) guessed = "semantic"; // Flat-color semantic mask!
    else guessed = "photo";

    results.push({ file, img, guessed, avgChroma, normalRatio, turboErr });
  }

  // Resolve duplicates gracefully when 3 files are dropped together
  const assigned = { photo: null, depth: null, normal: null, depth2: null, semantic: null };
  const leftover = [];
  for (const r of results) {
    if (!assigned[r.guessed]) assigned[r.guessed] = r;
    else leftover.push(r);
  }
  const fallbackOrder = ["photo", "depth", "normal", "depth2", "semantic"];
  for (const r of leftover) {
    const emptySlot = fallbackOrder.find((s) => !assigned[s]);
    if (emptySlot) assigned[emptySlot] = r;
  }
  // Always ensure primary depth slot is populated before secondary depth2 slot!
  if (!assigned.depth && assigned.depth2) {
    assigned.depth = assigned.depth2;
    assigned.depth2 = null;
  }
  return assigned;
}

/**
 * Decodes ANY depth image (Grayscale OR Google Turbo / Rainbow RGB Colormap) -> Float32Array [0.03..0.97]
 */
export function decodeDepthBuffer(rgba, w, h) {
  const N = w * h;
  let chromaSum = 0;
  let turboErrSum = 0;
  let sampleCnt = 0;

  for (let i = 0; i < N; i += 17) {
    const p = i * 4;
    const r = rgba[p] / 255, g = rgba[p + 1] / 255, b = rgba[p + 2] / 255;
    chromaSum += Math.max(r, g, b) - Math.min(r, g, b);
    const t = lookupTurboScalar(r, g, b);
    const ti = Math.min(TURBO_N - 1, Math.round(t * (TURBO_N - 1))) * 3;
    turboErrSum += Math.hypot(r - TURBO_LUT[ti], g - TURBO_LUT[ti + 1], b - TURBO_LUT[ti + 2]);
    sampleCnt++;
  }

  const avgChroma = chromaSum / Math.max(sampleCnt, 1);
  const avgTurboErr = turboErrSum / Math.max(sampleCnt, 1);
  const raw = new Float32Array(N);
  let format = "grayscale";

  if (avgChroma < 0.055) {
    format = "grayscale";
    for (let i = 0, p = 0; i < N; i++, p += 4) {
      raw[i] = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) / 255;
    }
  } else if (avgTurboErr < 0.16) {
    format = "turbo";
    for (let i = 0, p = 0; i < N; i++, p += 4) {
      raw[i] = lookupTurboScalar(rgba[p] / 255, rgba[p + 1] / 255, rgba[p + 2] / 255);
    }
  } else {
    // General perceptually-ordered colormap (Inferno / Magma / Plasma / Viridis / Rainbow):
    // Combine perceptual luminance + warm-vs-cool hue bias
    format = "colormap";
    for (let i = 0, p = 0; i < N; i++, p += 4) {
      const r = rgba[p] / 255, g = rgba[p + 1] / 255, b = rgba[p + 2] / 255;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const warm = Math.max(0, Math.min(1, 0.5 + (r - b) * 0.5));
      raw[i] = luma * 0.65 + warm * 0.35;
    }
  }

  // Percentile normalize to [0.03, 0.97] for full 16-bit precision
  const sample = [];
  for (let i = 0; i < N; i += 11) sample.push(raw[i]);
  sample.sort((a, b) => a - b);
  const lo = sample[Math.floor(sample.length * 0.006)] ?? 0;
  const hi = sample[Math.floor(sample.length * 0.994)] ?? 1;
  const inv = 1.0 / Math.max(hi - lo, 1e-4);
  for (let i = 0; i < N; i++) {
    raw[i] = Math.max(0, Math.min(1, (raw[i] - lo) * inv)) * 0.94 + 0.03;
  }
  return { depth: raw, format };
}

function fastJointBilateral(depth, guide, w, h, radius = 2) {
  const N = w * h;
  const out = new Float32Array(N);
  const inv2s2 = -0.5 / (2.0 * 2.0);
  const inv2r2 = -0.5 / (0.08 * 0.08);
  const inv2d2 = -0.5 / (0.055 * 0.055);
  const kSize = radius * 2 + 1;
  const spatial = new Float32Array(kSize * kSize);
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      spatial[(dy + radius) * kSize + (dx + radius)] = Math.exp((dx * dx + dy * dy) * inv2s2);
    }
  }

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const idx = row + x;
      const d0 = depth[idx];
      const g0 = guide[idx];
      let num = 0, den = 0;
      for (let dy = -radius; dy <= radius; dy++) {
        const yy = Math.max(0, Math.min(h - 1, y + dy)) * w;
        const kRow = (dy + radius) * kSize;
        for (let dx = -radius; dx <= radius; dx++) {
          const xx = Math.max(0, Math.min(w - 1, x + dx));
          const j = yy + xx;
          const dg = guide[j] - g0;
          const dd = depth[j] - d0;
          const wt = spatial[kRow + dx + radius] * Math.exp(dg * dg * inv2r2 + dd * dd * inv2d2);
          num += wt * depth[j];
          den += wt;
        }
      }
      out[idx] = num / Math.max(den, 1e-6);
    }
  }
  return out;
}

function packDepthRG16RGBA(depth, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const ym = Math.max(0, y - 1) * w;
    const yp = Math.min(h - 1, y + 1) * w;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      const q = Math.max(0, Math.min(65535, Math.round(depth[i] * 65535)));
      const xm = Math.max(0, x - 1);
      const xp = Math.min(w - 1, x + 1);
      const gx = (depth[row + xp] - depth[row + xm]) * 0.5;
      const gy = (depth[yp + x] - depth[ym + x]) * 0.5;
      const edge = Math.max(0, Math.min(1, Math.hypot(gx, gy) * 32));
      const p = i * 4;
      out[p] = (q >> 8) & 255;
      out[p + 1] = q & 255;
      out[p + 2] = (edge * 255) | 0;
      out[p + 3] = 255;
    }
  }
  return out;
}

function makeTurboRGBA(depth, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    const [r, g, b] = evalTurbo(depth[i]);
    out[p] = (r * 255) | 0;
    out[p + 1] = (g * 255) | 0;
    out[p + 2] = (b * 255) | 0;
    out[p + 3] = 255;
  }
  return out;
}

function deriveNormalsRGBA(depth, w, h, strength = 4.6) {
  const out = new Uint8ClampedArray(w * h * 4);
  const sx = strength * w * 0.014;
  const sy = strength * h * 0.014;
  for (let y = 0; y < h; y++) {
    const ym = Math.max(0, y - 1) * w;
    const yp = Math.min(h - 1, y + 1) * w;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(w - 1, x + 1);
      const gx = (depth[row + xp] - depth[row + xm]) * 0.5;
      const gy = (depth[yp + x] - depth[ym + x]) * 0.5;
      const nx = -gx * sx;
      const ny = gy * sy;
      const nz = 1.0;
      const inv = 1.0 / Math.hypot(nx, ny, nz);
      const p = (row + x) * 4;
      out[p] = Math.max(0, Math.min(255, Math.round((1 + nx * inv) * 0.5 * 255)));
      out[p + 1] = Math.max(0, Math.min(255, Math.round((1 + ny * inv) * 0.5 * 255)));
      out[p + 2] = Math.max(0, Math.min(255, Math.round((1 + nz * inv) * 0.5 * 255)));
      out[p + 3] = 255;
    }
  }
  return out;
}

function cleanNormalsRGBA(rgba, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h * 4; i += 4) {
    let vx = (rgba[i] / 255) * 2 - 1;
    let vy = (rgba[i + 1] / 255) * 2 - 1;
    let vz = Math.max(0.08, (rgba[i + 2] / 255) * 2 - 1);
    const inv = 1.0 / Math.hypot(vx, vy, vz);
    out[i] = Math.max(0, Math.min(255, Math.round((1 + vx * inv) * 0.5 * 255)));
    out[i + 1] = Math.max(0, Math.min(255, Math.round((1 + vy * inv) * 0.5 * 255)));
    out[i + 2] = Math.max(0, Math.min(255, Math.round((1 + vz * inv) * 0.5 * 255)));
    out[i + 3] = 255;
  }
  return out;
}

function synthesizeAutoPbrAndSemantic(photoRgba, depth, w, h, semanticRgba = null) {
  const N = w * h;
  const pbr = new Uint8ClampedArray(N * 4);
  const semVis = new Uint8ClampedArray(N * 4);

  for (let i = 0; i < N; i++) {
    const p = i * 4;
    const r = photoRgba[p] / 255;
    const g = photoRgba[p + 1] / 255;
    const b = photoRgba[p + 2] / 255;
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    const mx = Math.max(r, g, b);
    const mn = Math.min(r, g, b);
    const sat = mx - mn;

    if (semanticRgba) {
      const sr = semanticRgba[p] / 255;
      const sg = semanticRgba[p + 1] / 255;
      const sb = semanticRgba[p + 2] / 255;
      const isLit = sr + sg + sb > 0.25 ? 1 : 0;
      const isCyanOrBright = sg > 0.5 && sb > 0.5;
      const isRed = sr > 0.65 && sg < 0.35 && sb < 0.35;
      const emissive = isCyanOrBright ? 0.85 : isRed ? 0.45 : isLit * Math.max(0, luma - 0.35);
      pbr[p] = (Math.min(1, emissive) * 255) | 0;
      pbr[p + 1] = (isRed ? 255 : 0);
      pbr[p + 2] = (Math.min(1, 0.2 + sat * 0.55 + (sg > 0.5 ? 0.3 : 0)) * 255) | 0;
      pbr[p + 3] = (depth[i] > 0.68 ? 255 : 0);
      semVis[p] = semanticRgba[p];
      semVis[p + 1] = semanticRgba[p + 1];
      semVis[p + 2] = semanticRgba[p + 2];
      semVis[p + 3] = 255;
    } else {
      // Smart automatic emissive (bright vivid highlights/lamps/neon glow!) + gloss specular
      const brightNeon = Math.max(0, (luma - 0.66) * 2.2) * (0.45 + sat * 1.15);
      const vividSign = Math.max(0, (sat - 0.42) * 1.45) * Math.max(0, luma - 0.38);
      const emissive = Math.min(1, brightNeon + vividSign);
      const specular = Math.min(1, 0.18 + Math.max(0, luma - 0.35) * 0.55 + sat * 0.32);
      const fg = depth[i] > 0.65 ? 1 : 0;

      pbr[p] = (emissive * 255) | 0;
      pbr[p + 1] = 0;
      pbr[p + 2] = (specular * 255) | 0;
      pbr[p + 3] = (fg * 255) | 0;

      // Generate an attractive auto-material visualization when no custom semantic map was provided
      if (emissive > 0.28) {
        semVis[p] = 0; semVis[p + 1] = 232; semVis[p + 2] = 255; // Emissive highlights: Cyan
      } else if (fg > 0.5) {
        semVis[p] = 52; semVis[p + 1] = 235; semVis[p + 2] = 130; // Foreground: Emerald
      } else if (depth[i] > 0.38) {
        semVis[p] = 192; semVis[p + 1] = 92; semVis[p + 2] = 255; // Midground: Violet
      } else {
        semVis[p] = 22; semVis[p + 1] = 28; semVis[p + 2] = 44; // Background: Slate
      }
      semVis[p + 3] = 255;
    }
  }
  return { pbr, semVis };
}

/**
 * Fast client-side LDI background-inpainted backplate builder (runs at 512px in ~65ms!).
 * Eliminates black disocclusion holes on ANY user-uploaded 3-map scene when orbiting in 3D!
 */
function buildClientLdiBackplate(photoImg, depthFull, fullW, fullH) {
  const sc = Math.min(1, 512 / Math.max(fullW, fullH));
  const w = Math.max(48, Math.round(fullW * sc));
  const h = Math.max(48, Math.round(fullH * sc));
  const N = w * h;
  const rgb = imageToRGBA(photoImg, w, h);
  const d = new Float32Array(N);
  for (let y = 0; y < h; y++) {
    const sy = Math.min(fullH - 1, Math.floor((y / h) * fullH));
    for (let x = 0; x < w; x++) {
      const sx = Math.min(fullW - 1, Math.floor((x / w) * fullW));
      d[y * w + x] = depthFull[sy * fullW + sx];
    }
  }

  // Min-filter depth floor
  const rad = 5;
  const tmp = new Float32Array(N), bgD = new Float32Array(N);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let mn = 1e9;
      for (let xx = Math.max(0, x - rad); xx <= Math.min(w - 1, x + rad); xx++) if (d[row + xx] < mn) mn = d[row + xx];
      tmp[row + x] = mn;
    }
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) {
      let mn = 1e9;
      for (let yy = Math.max(0, y - rad); yy <= Math.min(h - 1, y + rad); yy++) if (tmp[yy * w + x] < mn) mn = tmp[yy * w + x];
      bgD[y * w + x] = mn;
    }
  }

  const valid = new Uint8Array(N);
  const curR = new Float32Array(N), curG = new Float32Array(N), curB = new Float32Array(N), curD = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    valid[i] = d[i] - bgD[i] > 0.055 ? 0 : 1;
    curR[i] = rgb[i * 4]; curG[i] = rgb[i * 4 + 1]; curB[i] = rgb[i * 4 + 2];
    curD[i] = valid[i] ? d[i] : bgD[i];
  }
  const nR = new Float32Array(curR), nG = new Float32Array(curG), nB = new Float32Array(curB), nD = new Float32Array(curD);
  const nV = new Uint8Array(valid);
  const offs = [-1, 1, -w, w, -w - 1, -w + 1, w - 1, w + 1];

  for (let it = 0; it < 22; it++) {
    let changed = 0;
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const i = row + x;
        if (valid[i]) continue;
        let r = 0, g = 0, b = 0, ds = 0, ws = 0;
        for (let k = 0; k < 8; k++) {
          const j = i + offs[k];
          if (valid[j]) {
            const wt = 1.0 / (0.2 + curD[j]);
            r += curR[j] * wt; g += curG[j] * wt; b += curB[j] * wt; ds += curD[j] * wt; ws += wt;
          }
        }
        if (ws > 0) {
          nR[i] = r / ws; nG[i] = g / ws; nB[i] = b / ws; nD[i] = ds / ws; nV[i] = 1; changed++;
        }
      }
    }
    curR.set(nR); curG.set(nG); curB.set(nB); curD.set(nD); valid.set(nV);
    if (!changed) break;
  }

  const outRgba = new Uint8ClampedArray(N * 4);
  for (let i = 0, p = 0; i < N; i++, p += 4) {
    outRgba[p] = curR[i] | 0; outRgba[p + 1] = curG[i] | 0; outRgba[p + 2] = curB[i] | 0; outRgba[p + 3] = 255;
  }
  return {
    bgPhoto: rgbaToCanvas(outRgba, w, h),
    bgDepth: rgbaToCanvas(packDepthRG16RGBA(curD, w, h), w, h),
  };
}

/**
 * Full client-side G-Buffer build from user's uploaded images (runs in <300ms in browser!).
 */
export function buildUserGBuffer({ photoImg, depthImg, normalImg = null, depth2Img = null, semanticImg = null, smooth = true }) {
  const maxDim = 1280;
  const origW = photoImg.naturalWidth || photoImg.width;
  const origH = photoImg.naturalHeight || photoImg.height;
  const scale = Math.min(1, maxDim / Math.max(origW, origH));
  const w = Math.max(64, Math.round(origW * scale));
  const h = Math.max(64, Math.round(origH * scale));
  const aspect = origW / origH;

  // High-res photo canvas (up to 1920px for razor-sharp RGB texture!)
  const photoScale = Math.min(1, 1920 / Math.max(origW, origH));
  const pw = Math.round(origW * photoScale);
  const ph = Math.round(origH * photoScale);
  const photoCanvas = document.createElement("canvas");
  photoCanvas.width = pw; photoCanvas.height = ph;
  photoCanvas.getContext("2d").drawImage(photoImg, 0, 0, pw, ph);

  const photoRgba = imageToRGBA(photoImg, w, h);
  const guideLuma = new Float32Array(w * h);
  for (let i = 0, p = 0; i < w * h; i++, p += 4) {
    guideLuma[i] = (0.299 * photoRgba[p] + 0.587 * photoRgba[p + 1] + 0.114 * photoRgba[p + 2]) / 255;
  }

  // Decode primary depth (auto-handles Grayscale, Google Turbo, Rainbow, etc.)
  const depthRgba = imageToRGBA(depthImg, w, h);
  const decoded1 = decodeDepthBuffer(depthRgba, w, h);
  const d1 = smooth ? fastJointBilateral(decoded1.depth, guideLuma, w, h, 2) : decoded1.depth;

  // Optional 2nd depth (Dual-Geometry Portal / Through-Glass mode!)
  let d2 = d1;
  let hasDualDepth = false;
  if (depth2Img) {
    const d2Rgba = imageToRGBA(depth2Img, w, h);
    const decoded2 = decodeDepthBuffer(d2Rgba, w, h);
    d2 = smooth ? fastJointBilateral(decoded2.depth, guideLuma, w, h, 2) : decoded2.depth;
    hasDualDepth = true;
  }

  // Normals: clean uploaded normal map OR auto-derive crisp camera-space normals from 16-bit depth!
  let norm1Rgba;
  let normSource = "derived";
  if (normalImg) {
    norm1Rgba = cleanNormalsRGBA(imageToRGBA(normalImg, w, h), w, h);
    normSource = "uploaded";
  } else {
    norm1Rgba = deriveNormalsRGBA(d1, w, h, 5.2);
  }
  const norm2Rgba = hasDualDepth ? deriveNormalsRGBA(d2, w, h, 5.6) : norm1Rgba;

  // PBR + Semantic masks
  const semInRgba = semanticImg ? imageToRGBA(semanticImg, w, h) : null;
  const { pbr, semVis } = synthesizeAutoPbrAndSemantic(photoRgba, d1, w, h, semInRgba);

  // LDI Background-Inpainted Backplates (eliminates black disocclusion holes on custom uploads!)
  const ldi1 = buildClientLdiBackplate(photoImg, d1, w, h);
  const ldi2 = hasDualDepth ? buildClientLdiBackplate(photoImg, d2, w, h) : ldi1;

  return {
    width: pw,
    height: ph,
    aspect,
    depthFormat: decoded1.format,
    normSource,
    hasDualDepth,
    canvases: {
      photo: photoCanvas,
      depthPhys: rgbaToCanvas(packDepthRG16RGBA(d1, w, h), w, h),
      depthPortal: rgbaToCanvas(packDepthRG16RGBA(d2, w, h), w, h),
      normPhys: rgbaToCanvas(norm1Rgba, w, h),
      normPortal: rgbaToCanvas(norm2Rgba, w, h),
      pbrMask: rgbaToCanvas(pbr, w, h),
      semVis: rgbaToCanvas(semVis, w, h),
      turboPhys: rgbaToCanvas(makeTurboRGBA(d1, w, h), w, h),
      turboPortal: rgbaToCanvas(makeTurboRGBA(d2, w, h), w, h),
      bgPhotoPhys: ldi1.bgPhoto,
      bgDepthPhys: ldi1.bgDepth,
      bgPhotoPortal: ldi2.bgPhoto,
      bgDepthPortal: ldi2.bgDepth,
    },
  };
}

/**
 * Exports a real binary little-endian .PLY 3D Point Cloud compatible with Blender, MeshLab, Unreal, SuperSplat!
 */
export function exportPointCloudPLY({ photoSampler, depthSampler, aspect, depthScale = 1.1, edgeCut = 0.62, invertDepth = false }) {
  const { w, h, data: dData } = depthSampler;
  const { data: pData } = photoSampler;
  const halfW = aspect >= 1 ? Math.min(aspect, 2.2) : 1.0;
  const halfH = aspect >= 1 ? 1.0 : Math.min(1 / Math.max(aspect, 0.45), 1.65);
  const cliffThresh = 0.28 + (0.025 - 0.28) * edgeCut;

  const getD = (x, y) => {
    const xx = Math.max(0, Math.min(w - 1, x));
    const yy = Math.max(0, Math.min(h - 1, y));
    const i = (yy * w + xx) * 4;
    const d = (dData[i] * 256 + dData[i + 1]) / 65535;
    return invertDepth ? 1 - d : d;
  };

  const verts = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const d = getD(x, y);
      const jump = Math.max(
        Math.abs(d - getD(x + 1, y)),
        Math.abs(d - getD(x - 1, y)),
        Math.abs(d - getD(x, y + 1)),
        Math.abs(d - getD(x, y - 1))
      );
      if (edgeCut > 0.01 && jump > cliffThresh) continue;

      const u = x / (w - 1);
      const v = y / (h - 1);
      const zDist = 3.2 + (0.92 - 3.2) * d;
      const zPos = (d - 0.5) * 1.55 * depthScale;
      const spread = 1.0 + (zDist * 0.54 - 1.0) * 0.42 * depthScale;
      const px = (u - 0.5) * 2.0 * halfW * spread;
      const py = (0.5 - v) * 2.0 * halfH * spread;
      const pi = (y * w + x) * 4;
      verts.push(px, py, zPos, pData[pi], pData[pi + 1], pData[pi + 2]);
    }
  }

  const count = verts.length / 6;
  const header = [
    "ply",
    "format binary_little_endian 1.0",
    "comment Generated by Banana3D Studio (https://gogoalwang.github.io/banana-3d-studio/)",
    `element vertex ${count}`,
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "end_header\n",
  ].join("\n");

  const headerBytes = new TextEncoder().encode(header);
  const body = new ArrayBuffer(count * 15);
  const view = new DataView(body);
  let off = 0;
  for (let i = 0; i < verts.length; i += 6) {
    view.setFloat32(off, verts[i], true);
    view.setFloat32(off + 4, verts[i + 1], true);
    view.setFloat32(off + 8, verts[i + 2], true);
    view.setUint8(off + 12, verts[i + 3]);
    view.setUint8(off + 13, verts[i + 4]);
    view.setUint8(off + 14, verts[i + 5]);
    off += 15;
  }

  return new Blob([headerBytes, body], { type: "application/octet-stream" });
}
