#!/usr/bin/env node
/**
 * Builds pixel-aligned Day + Night 3D G-Buffer + 2-Layer LDI Backplates for Wangjing SOHO (望京SOHO).
 * Outputs to assets/soho/:
 *  - photo_day.webp            (Pixel-aligned sunlit daytime Wangjing SOHO)
 *  - photo_night.webp          (User's real nighttime Wangjing SOHO)
 *  - depth_rg16.png            (12-bit clean RG16 metric depth, sky=0.02 cleanly separated!)
 *  - depth_turbo.webp          (Google Turbo depth visualization)
 *  - normals.webp              (Clean camera-space 3D curved surface normals)
 *  - pbr_mask.webp             (RGBA: R=night emissive LEDs+trails, G=car light trails, B=glass/metal specular, A=sky mask)
 *  - semantic_vis.webp         (Vibrant semantic visualization)
 *  - bg_day.webp / bg_night.webp / bg_depth_rg16.png (2-Layer LDI inpainted backplates -> ZERO black holes!)
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const args = {};
for (let i = 2; i < process.argv.length; i += 2) {
  args[process.argv[i].replace(/^--/, "")] = process.argv[i + 1];
}

const outDir = args["out-dir"];
const W = Number(args.width || 816);
const H = Number(args.height || 1200);
const N = W * H;

function loadRGB(filePath, w = W, h = H) {
  const tmp = `/tmp/soho_in_${process.pid}_${Math.random().toString(36).slice(2)}.raw`;
  execFileSync("python3", [
    "-c",
    `from PIL import Image; im=Image.open(r'''${filePath}''').convert('RGB').resize((${w},${h}), Image.Resampling.LANCZOS); open('${tmp}','wb').write(im.tobytes())`,
  ]);
  const buf = fs.readFileSync(tmp);
  fs.unlinkSync(tmp);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

function saveWebP(filePath, bytes, mode = "RGB", q = 91) {
  const tmp = `/tmp/soho_out_${process.pid}_${Math.random().toString(36).slice(2)}.raw`;
  fs.writeFileSync(tmp, bytes);
  execFileSync("python3", [
    "-c",
    `from PIL import Image; raw=open('${tmp}','rb').read(); Image.frombytes('${mode}',(${W},${H}),raw).save(r'''${filePath}''','WEBP',quality=${q},method=4)`,
  ]);
  fs.unlinkSync(tmp);
}

function saveRG16PNG(filePath, depth) {
  const out = new Uint8Array(N * 3);
  for (let y = 0; y < H; y++) {
    const ym = Math.max(0, y - 1) * W, yp = Math.min(H - 1, y + 1) * W, row = y * W;
    for (let x = 0; x < W; x++) {
      const i = row + x;
      const q = Math.max(0, Math.min(65535, Math.round(depth[i] * 65535)));
      const xm = Math.max(0, x - 1), xp = Math.min(W - 1, x + 1);
      const gx = (depth[row + xp] - depth[row + xm]) * 0.5;
      const gy = (depth[yp + x] - depth[ym + x]) * 0.5;
      const edge = Math.max(0, Math.min(1, Math.hypot(gx, gy) * 32));
      const p = i * 3;
      out[p] = (q >> 8) & 255;
      out[p + 1] = q & 0xF0;
      out[p + 2] = ((edge * 255) | 0) & 0xF0;
    }
  }
  const tmp = `/tmp/soho_rg_${process.pid}_${Math.random().toString(36).slice(2)}.raw`;
  fs.writeFileSync(tmp, out);
  execFileSync("python3", [
    "-c",
    `from PIL import Image; raw=open('${tmp}','rb').read(); Image.frombytes('RGB',(${W},${H}),raw).save(r'''${filePath}''',optimize=True)`,
  ]);
  fs.unlinkSync(tmp);
}

function rgbToLuma(rgb) {
  const out = new Float32Array(N);
  for (let i = 0, p = 0; i < N; i++, p += 3) out[i] = (0.299 * rgb[p] + 0.587 * rgb[p + 1] + 0.114 * rgb[p + 2]) / 255;
  return out;
}

function alignToRef(refLuma, mapRgb, label, maxShift = 18) {
  const step = 4, sw = Math.floor(W / step), sh = Math.floor(H / step);
  const gradFrom = (fn) => {
    const g = new Float32Array(sw * sh);
    for (let y = 1; y < sh - 1; y++) {
      for (let x = 1; x < sw - 1; x++) {
        g[y * sw + x] = Math.hypot(fn(x + 1, y) - fn(x - 1, y), fn(x, y + 1) - fn(x, y - 1));
      }
    }
    let m = 0; for (let i = 0; i < g.length; i++) m += g[i]; m /= g.length;
    let v = 0; for (let i = 0; i < g.length; i++) { g[i] -= m; v += g[i] * g[i]; }
    const inv = 1 / (Math.sqrt(v / g.length) + 1e-6);
    for (let i = 0; i < g.length; i++) g[i] *= inv;
    return g;
  };
  const ga = gradFrom((x, y) => refLuma[y * step * W + x * step]);
  const gb = gradFrom((x, y) => {
    const p = (y * step * W + x * step) * 3;
    return (0.299 * mapRgb[p] + 0.587 * mapRgb[p + 1] + 0.114 * mapRgb[p + 2]) / 255;
  });
  const s = Math.floor(maxShift / step);
  let best = -1e9, bdx = 0, bdy = 0;
  for (let dy = -s; dy <= s; dy++) {
    for (let dx = -s; dx <= s; dx++) {
      let sum = 0, cnt = 0;
      for (let y = Math.max(0, dy); y < Math.min(sh, sh + dy); y++) {
        for (let x = Math.max(0, dx); x < Math.min(sw, sw + dx); x++) {
          sum += ga[y * sw + x] * gb[(y - dy) * sw + (x - dx)];
          cnt++;
        }
      }
      const sc = sum / Math.max(cnt, 1);
      if (sc > best) { best = sc; bdx = dx * step; bdy = dy * step; }
    }
  }
  console.log(`[${label}] alignment: dx=${bdx}, dy=${bdy}, corr=${best.toFixed(4)}`);
  if (bdx === 0 && bdy === 0) return mapRgb;
  const out = new Uint8Array(mapRgb.length);
  for (let y = 0; y < H; y++) {
    const sy = Math.max(0, Math.min(H - 1, y - bdy));
    for (let x = 0; x < W; x++) {
      const sx = Math.max(0, Math.min(W - 1, x - bdx));
      const d = (y * W + x) * 3, src = (sy * W + sx) * 3;
      out[d] = mapRgb[src]; out[d + 1] = mapRgb[src + 1]; out[d + 2] = mapRgb[src + 2];
    }
  }
  return out;
}

function boxBlur(src, radius) {
  const tmp = new Float32Array(N), out = new Float32Array(N), win = radius * 2 + 1;
  for (let y = 0; y < H; y++) {
    const row = y * W; let s = 0;
    for (let dx = -radius; dx <= radius; dx++) s += src[row + Math.max(0, Math.min(W - 1, dx))];
    for (let x = 0; x < W; x++) {
      tmp[row + x] = s / win;
      s += src[row + Math.min(W - 1, x + radius + 1)] - src[row + Math.max(0, x - radius)];
    }
  }
  for (let x = 0; x < W; x++) {
    let s = 0;
    for (let dy = -radius; dy <= radius; dy++) s += tmp[Math.max(0, Math.min(H - 1, dy)) * W + x];
    for (let y = 0; y < H; y++) {
      out[y * W + x] = s / win;
      s += tmp[Math.min(H - 1, y + radius + 1) * W + x] - tmp[Math.max(0, y - radius) * W + x];
    }
  }
  return out;
}

function erodeDepth(src, radius) {
  const tmp = new Float32Array(N), out = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      let mn = 1e9;
      for (let xx = Math.max(0, x - radius); xx <= Math.min(W - 1, x + radius); xx++) if (src[row + xx] < mn) mn = src[row + xx];
      tmp[row + x] = mn;
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      let mn = 1e9;
      for (let yy = Math.max(0, y - radius); yy <= Math.min(H - 1, y + radius); yy++) if (tmp[yy * W + x] < mn) mn = tmp[yy * W + x];
      out[y * W + x] = mn;
    }
  }
  return out;
}

function jointBilateral(depth, guide, radius = 3) {
  const out = new Float32Array(N);
  const inv2s2 = -0.5 / (2.4 * 2.4), inv2r2 = -0.5 / (0.075 * 0.075), inv2d2 = -0.5 / (0.055 * 0.055);
  const kSize = radius * 2 + 1;
  const sp = new Float32Array(kSize * kSize);
  for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) sp[(dy + radius) * kSize + (dx + radius)] = Math.exp((dx * dx + dy * dy) * inv2s2);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const idx = row + x, d0 = depth[idx], g0 = guide[idx];
      let num = 0, den = 0;
      for (let dy = -radius; dy <= radius; dy++) {
        const yy = Math.max(0, Math.min(H - 1, y + dy)) * W, kRow = (dy + radius) * kSize;
        for (let dx = -radius; dx <= radius; dx++) {
          const j = yy + Math.max(0, Math.min(W - 1, x + dx));
          const dg = guide[j] - g0, dd = depth[j] - d0;
          const wt = sp[kRow + dx + radius] * Math.exp(dg * dg * inv2r2 + dd * dd * inv2d2);
          num += wt * depth[j]; den += wt;
        }
      }
      out[idx] = num / Math.max(den, 1e-6);
    }
  }
  return out;
}

function turboRGB(depth) {
  const out = new Uint8Array(N * 3);
  for (let i = 0, p = 0; i < N; i++, p += 3) {
    const x = Math.max(0, Math.min(1, depth[i]));
    const r = Math.max(0, Math.min(1, 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))));
    const g = Math.max(0, Math.min(1, 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))));
    const b = Math.max(0, Math.min(1, 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))));
    out[p] = (r * 255) | 0; out[p + 1] = (g * 255) | 0; out[p + 2] = (b * 255) | 0;
  }
  return out;
}

function buildInpaintedBackplate(photoRgb, depth, mSkyS) {
  // Pure-sky skyline backplate: in the sky/tower zone (above horizon), fill strictly from sky pixels
  // so rotating the 3 curved towers reveals 100% pure uninterrupted sky behind every peak!
  const bgDepth = erodeDepth(depth, 18);
  const smoothBgDepth = boxBlur(bgDepth, 10);
  const mask = new Uint8Array(N);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (y < H * 0.67) {
        // Above the tree line: ONLY sky (or distant far skyline) is valid background; towers & bright lobbies are foreground!
        mask[i] = mSkyS[i] > 0.60 ? 1 : 0;
      } else {
        mask[i] = depth[i] - smoothBgDepth[i] > 0.048 ? 0 : 1;
      }
    }
  }
  // Dilate occluded mask by 6px so anti-aliased bright tower rims NEVER leak into pure sky backplate!
  const maskDil = new Uint8Array(mask);
  for (let y = 6; y < H - 6; y++) {
    for (let x = 6; x < W - 6; x++) {
      const i = y * W + x;
      if (!mask[i]) continue;
      let touch = false;
      for (let d = -6; d <= 6 && !touch; d += 2) {
        if (!mask[i + d] || !mask[i + d * W]) touch = true;
      }
      if (touch) maskDil[i] = 0;
    }
  }
  let curRgb = new Float32Array(N * 3), curD = new Float32Array(N), valid = new Uint8Array(maskDil);
  for (let i = 0; i < N; i++) {
    curRgb[i * 3] = photoRgb[i * 3]; curRgb[i * 3 + 1] = photoRgb[i * 3 + 1]; curRgb[i * 3 + 2] = photoRgb[i * 3 + 2];
    curD[i] = valid[i] ? depth[i] : (i < H * 0.64 * W ? 0.04 : smoothBgDepth[i]);
  }
  let nextRgb = new Float32Array(curRgb), nextD = new Float32Array(curD), nextValid = new Uint8Array(valid);
  const offs = [
    [-1, 0, 1.0], [1, 0, 1.0], [0, -1, 1.0], [0, 1, 1.0],
    [-1, -1, 0.707], [1, -1, 0.707], [-1, 1, 0.707], [1, 1, 0.707],
  ];
  for (let it = 0; it < 160; it++) {
    let changed = 0;
    for (let y = 1; y < H - 1; y++) {
      const row = y * W;
      for (let x = 1; x < W - 1; x++) {
        const i = row + x;
        if (valid[i]) continue;
        let r = 0, g = 0, b = 0, ds = 0, ws = 0;
        for (let k = 0; k < 8; k++) {
          const [dx, dy, kw] = offs[k];
          const j = (y + dy) * W + (x + dx);
          if (valid[j]) {
            const wt = kw / (0.12 + curD[j]);
            r += curRgb[j * 3] * wt; g += curRgb[j * 3 + 1] * wt; b += curRgb[j * 3 + 2] * wt; ds += curD[j] * wt; ws += wt;
          }
        }
        if (ws > 0) {
          nextRgb[i * 3] = r / ws; nextRgb[i * 3 + 1] = g / ws; nextRgb[i * 3 + 2] = b / ws;
          nextD[i] = ds / ws; nextValid[i] = 1; changed++;
        }
      }
    }
    curRgb.set(nextRgb); curD.set(nextD); valid.set(nextValid);
    if (!changed) break;
  }
  const rCh = new Float32Array(N), gCh = new Float32Array(N), bCh = new Float32Array(N);
  for (let i = 0; i < N; i++) { rCh[i] = curRgb[i * 3]; gCh[i] = curRgb[i * 3 + 1]; bCh[i] = curRgb[i * 3 + 2]; }
  const rBl = boxBlur(rCh, 6), gBl = boxBlur(gCh, 6), bBl = boxBlur(bCh, 6);
  const finalRgb = new Uint8Array(N * 3);
  for (let i = 0; i < N; i++) {
    const p = i * 3;
    if (maskDil[i]) { finalRgb[p] = photoRgb[p]; finalRgb[p + 1] = photoRgb[p + 1]; finalRgb[p + 2] = photoRgb[p + 2]; }
    else { finalRgb[p] = Math.min(255, rBl[i]) | 0; finalRgb[p + 1] = Math.min(255, gBl[i]) | 0; finalRgb[p + 2] = Math.min(255, bBl[i]) | 0; }
  }
  return { bgRgb: finalRgb, bgDepth: boxBlur(curD, 5) };
}

fs.mkdirSync(outDir, { recursive: true });
console.log("Loading Wangjing SOHO Night + Day + G-Buffer maps...");
const nightRgb = loadRGB(args["night-in"]);
const nightLuma = rgbToLuma(nightRgb);
const dayRgb = alignToRef(nightLuma, loadRGB(args["day-in"]), "day");
const depthRaw = alignToRef(nightLuma, loadRGB(args["depth-in"]), "depth");
const normRaw = alignToRef(nightLuma, loadRGB(args["normal-in"]), "normal");
const semRaw = alignToRef(nightLuma, loadRGB(args["semantic-in"]), "semantic");

// Normalize & smooth metric depth (sky cleanly clamped to ~0.04 so towers stand cleanly in 3D!)
const dLuma = rgbToLuma(depthRaw);
const sample = [];
for (let i = 0; i < N; i += 8) sample.push(dLuma[i]);
sample.sort((a, b) => a - b);
const lo = sample[Math.floor(sample.length * 0.005)];
const hi = sample[Math.floor(sample.length * 0.995)];
const inv = 1 / Math.max(hi - lo, 1e-4);
let depth = new Float32Array(N);
for (let i = 0; i < N; i++) depth[i] = Math.max(0, Math.min(1, (dLuma[i] - lo) * inv)) * 0.94 + 0.03;
depth = jointBilateral(depth, nightLuma, 3);

// Clean & normalize 3D surface normals (support optional --flip-x if generator used -X pinkish red)
const flipX = args["flip-x"] === "1" ? -1 : 1;
const normOut = new Uint8Array(N * 3);
for (let i = 0; i < N * 3; i += 3) {
  let vx = ((normRaw[i] / 255) * 2 - 1) * flipX;
  let vy = (normRaw[i + 1] / 255) * 2 - 1;
  let vz = Math.max(0.08, (normRaw[i + 2] / 255) * 2 - 1);
  const l = 1 / Math.hypot(vx, vy, vz);
  normOut[i] = Math.max(0, Math.min(255, Math.round((1 + vx * l) * 0.5 * 255)));
  normOut[i + 1] = Math.max(0, Math.min(255, Math.round((1 + vy * l) * 0.5 * 255)));
  normOut[i + 2] = Math.max(0, Math.min(255, Math.round((1 + vz * l) * 0.5 * 255)));
}

// Extract semantic + PBR channels (R=night LEDs+trails emissive, G=car trails, B=glass/metal specular, A=sky)
const mSky = new Float32Array(N), mLed = new Float32Array(N), mTrail = new Float32Array(N), mFacade = new Float32Array(N), mTree = new Float32Array(N);
const semVis = new Uint8Array(N * 3);
const palette = [
  [36, 98, 255],    // 0: Blue -> Sky
  [0, 236, 255],    // 1: Cyan -> Glowing LEDs & Windows
  [255, 62, 118],   // 2: Red -> Car Light Trails
  [255, 212, 74],   // 3: Yellow -> Curved Aluminum/Glass Towers
  [52, 232, 134],   // 4: Green -> Plaza Park Trees
  [18, 22, 34],     // 5: Black -> Asphalt/Ground
];
for (let i = 0, p = 0; i < N; i++, p += 3) {
  const r = semRaw[p] / 255, g = semRaw[p + 1] / 255, b = semRaw[p + 2] / 255;
  const dists = [
    r * r + g * g + (b - 1) ** 2,
    r * r + (g - 1) ** 2 + (b - 1) ** 2,
    (r - 1) ** 2 + g * g + b * b,
    (r - 1) ** 2 + (g - 1) ** 2 + b * b,
    r * r + (g - 1) ** 2 + b * b,
    r * r + g * g + b * b,
  ];
  let best = 0;
  for (let c = 1; c < 6; c++) if (dists[c] < dists[best]) best = c;
  if (best === 0) mSky[i] = 1;
  else if (best === 1) mLed[i] = 1;
  else if (best === 2) mTrail[i] = 1;
  else if (best === 3) mFacade[i] = 1;
  else if (best === 4) mTree[i] = 1;
  semVis[p] = palette[best][0]; semVis[p + 1] = palette[best][1]; semVis[p + 2] = palette[best][2];
}

const mSkyS = boxBlur(mSky, 2), mLedS = boxBlur(mLed, 2), mTrailS = boxBlur(mTrail, 2), mFacadeS = boxBlur(mFacade, 2);

// Ensure sky depth is clean flat far plane (0.04) so towering peaks float cleanly against the sky!
for (let i = 0; i < N; i++) {
  if (mSkyS[i] > 0.65 && depth[i] < 0.22) depth[i] = 0.04;
}

const pbrMask = new Uint8Array(N * 4);
for (let i = 0; i < N; i++) {
  const luma = nightLuma[i];
  const emissive = Math.min(1, mLedS[i] * (0.48 + 0.6 * luma) + mTrailS[i] * (0.55 + 0.55 * luma) + (1 - mSkyS[i]) * Math.max(0, (luma - 0.72) * 1.6));
  const specular = Math.min(1, mFacadeS[i] * 0.85 + mLedS[i] * 0.55 + mTrailS[i] * 0.45 + 0.12) * (1 - mSkyS[i]);
  const p4 = i * 4;
  pbrMask[p4] = (emissive * 255) | 0;
  pbrMask[p4 + 1] = (mTrailS[i] * 255) | 0;
  pbrMask[p4 + 2] = (specular * 255) | 0;
  pbrMask[p4 + 3] = (mSkyS[i] * 255) | 0;
}

console.log("Building Day & Night LDI pure-sky inpainted backplates...");
const bgDay = buildInpaintedBackplate(dayRgb, depth, mSkyS);
const bgNight = buildInpaintedBackplate(nightRgb, depth, mSkyS);

saveWebP(path.join(outDir, "photo_day.webp"), dayRgb, "RGB", 92);
saveWebP(path.join(outDir, "photo_night.webp"), nightRgb, "RGB", 92);
saveRG16PNG(path.join(outDir, "depth_rg16.png"), depth);
saveWebP(path.join(outDir, "depth_turbo.webp"), turboRGB(depth), "RGB", 90);
saveWebP(path.join(outDir, "normals.webp"), normOut, "RGB", 92);
saveWebP(path.join(outDir, "pbr_mask.webp"), pbrMask, "RGBA", 92);
saveWebP(path.join(outDir, "semantic_vis.webp"), semVis, "RGB", 92);
saveWebP(path.join(outDir, "bg_day.webp"), bgDay.bgRgb, "RGB", 86);
saveWebP(path.join(outDir, "bg_night.webp"), bgNight.bgRgb, "RGB", 86);
saveRG16PNG(path.join(outDir, "bg_depth_rg16.png"), bgNight.bgDepth);

console.log("SUCCESS: Wangjing SOHO Day+Night 3D assets generated in", outDir);
