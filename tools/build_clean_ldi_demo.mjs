#!/usr/bin/env node
/**
 * Builds ultra-clean 3D demo G-Buffer + Layered Depth Image (LDI) background-inpainted backplates!
 * Fixes:
 *  1. Removes stray floating triangle artifact at far top-right corner
 *  2. Removes extreme 2px overhead-wire depth spikes that caused black X-slashes in 3D Mesh/Cloud
 *  3. Calibrates GTA VI 3D Portal depth to a sculptural, cohesive diorama range (no cavernous detached voids)
 *  4. Synthesizes depth-aware background-inpainted LDI backplates (bg_photo + bg_depth) so orbiting
 *     3D Mesh & Point Cloud reveals seamless reconstructed walls/sky behind foreground objects instead of black holes!
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const sourceDir = process.argv[2];
if (!sourceDir) {
  console.error("Usage: node tools/build_clean_ldi_demo.mjs <source-assets-dir>");
  process.exit(1);
}
const srcAssets = path.resolve(sourceDir);
const dstAssets = fileURLToPath(new URL("../assets/demo/", import.meta.url));
const W = 1280, H = 720, N = W * H;

function loadRGB(filePath, w = W, h = H) {
  const tmp = `/tmp/ldi_in_${process.pid}_${Math.random().toString(36).slice(2)}.raw`;
  execFileSync("python3", [
    "-c",
    `import sys; from PIL import Image; im=Image.open(sys.argv[1]).convert('RGB').resize((${w},${h}), Image.Resampling.BILINEAR); open('${tmp}','wb').write(im.tobytes())`,
    filePath,
  ]);
  const buf = fs.readFileSync(tmp);
  fs.unlinkSync(tmp);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

function saveWebP(filePath, rgb, w = W, h = H, q = 90) {
  const tmp = `/tmp/ldi_out_${process.pid}_${Math.random().toString(36).slice(2)}.raw`;
  fs.writeFileSync(tmp, rgb);
  execFileSync("python3", [
    "-c",
    `import sys; from PIL import Image; raw=open('${tmp}','rb').read(); Image.frombytes('RGB',(${w},${h}),raw).save(sys.argv[1],'WEBP',quality=${q},method=4)`,
    filePath,
  ]);
  fs.unlinkSync(tmp);
}

function saveRG16PNG(filePath, depth, w = W, h = H) {
  const out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const ym = Math.max(0, y - 1) * w, yp = Math.min(h - 1, y + 1) * w, row = y * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      const q = Math.max(0, Math.min(65535, Math.round(depth[i] * 65535)));
      const xm = Math.max(0, x - 1), xp = Math.min(w - 1, x + 1);
      const gx = (depth[row + xp] - depth[row + xm]) * 0.5;
      const gy = (depth[yp + x] - depth[ym + x]) * 0.5;
      const edge = Math.max(0, Math.min(1, Math.hypot(gx, gy) * 32));
      const p = i * 3;
      out[p] = (q >> 8) & 255;
      out[p + 1] = q & 0xF0; // clean 12-bit = 4096 smooth steps, super compact lossless PNG!
      out[p + 2] = ((edge * 255) | 0) & 0xF0;
    }
  }
  const tmp = `/tmp/ldi_rg_${process.pid}_${Math.random().toString(36).slice(2)}.raw`;
  fs.writeFileSync(tmp, out);
  execFileSync("python3", [
    "-c",
    `import sys; from PIL import Image; raw=open('${tmp}','rb').read(); Image.frombytes('RGB',(${w},${h}),raw).save(sys.argv[1],optimize=True)`,
    filePath,
  ]);
  fs.unlinkSync(tmp);
}

function unpackRG16(rgb) {
  const d = new Float32Array(N);
  for (let i = 0, p = 0; i < N; i++, p += 3) {
    d[i] = (rgb[p] * 256 + rgb[p + 1]) / 65535;
  }
  return d;
}

function turboRGB(depth) {
  const out = new Uint8Array(N * 3);
  for (let i = 0, p = 0; i < N; i++, p += 3) {
    const x = Math.max(0, Math.min(1, depth[i]));
    const r = Math.max(0, Math.min(1, 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))));
    const g = Math.max(0, Math.min(1, 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))));
    const b = Math.max(0, Math.min(1, 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))));
    out[p] = (r * 255) | 0;
    out[p + 1] = (g * 255) | 0;
    out[p + 2] = (b * 255) | 0;
  }
  return out;
}

// Fast separable min-filter (erodes bright foreground spikes to expose local background floor)
function erodeDepth(src, radius) {
  const tmp = new Float32Array(N);
  const out = new Float32Array(N);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      let mn = 1e9;
      const x0 = Math.max(0, x - radius), x1 = Math.min(W - 1, x + radius);
      for (let xx = x0; xx <= x1; xx++) if (src[row + xx] < mn) mn = src[row + xx];
      tmp[row + x] = mn;
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      let mn = 1e9;
      const y0 = Math.max(0, y - radius), y1 = Math.min(H - 1, y + radius);
      for (let yy = y0; yy <= y1; yy++) if (tmp[yy * W + x] < mn) mn = tmp[yy * W + x];
      out[y * W + x] = mn;
    }
  }
  return out;
}

function boxBlur(src, radius) {
  const tmp = new Float32Array(N);
  const out = new Float32Array(N);
  const win = radius * 2 + 1;
  for (let y = 0; y < H; y++) {
    const row = y * W;
    let s = 0;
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

/**
 * Depth-Aware Background Inpainting for LDI Backplate:
 * Propagates farther (background) RGB color & depth inward underneath closer foreground objects!
 * Eliminates black disocclusion holes completely when rotating 3D Mesh or Point Cloud!
 */
function buildInpaintedBackplate(photoRgb, depth, iterations = 64) {
  // Radius 24 erodes even wide foreground kiosks & NCB lightbox cleanly down to the flat shopfront/sidewalk plane!
  const bgDepth = erodeDepth(depth, 24);
  const smoothBgDepth = boxBlur(bgDepth, 12);

  const mask = new Uint8Array(N); // 1 = valid background pixel, 0 = occluded by closer foreground
  for (let i = 0; i < N; i++) {
    mask[i] = depth[i] - smoothBgDepth[i] > 0.042 ? 0 : 1;
  }
  // Slightly dilate the occluded region by 2px to avoid foreground color bleed halos
  const maskDil = new Uint8Array(mask);
  for (let y = 2; y < H - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      const i = y * W + x;
      if (!mask[i]) continue;
      if (!mask[i - 1] || !mask[i + 1] || !mask[i - W] || !mask[i + W] || !mask[i - 2] || !mask[i + 2]) {
        maskDil[i] = 0;
      }
    }
  }

  let curRgb = new Float32Array(N * 3);
  let curD = new Float32Array(N);
  let valid = new Uint8Array(maskDil);
  for (let i = 0; i < N; i++) {
    curRgb[i * 3] = photoRgb[i * 3];
    curRgb[i * 3 + 1] = photoRgb[i * 3 + 1];
    curRgb[i * 3 + 2] = photoRgb[i * 3 + 2];
    curD[i] = valid[i] ? depth[i] : smoothBgDepth[i];
  }

  let nextRgb = new Float32Array(curRgb);
  let nextD = new Float32Array(curD);
  let nextValid = new Uint8Array(valid);

  // Smooth 1px isotropic background flood-fill (zero diamond stepping!)
  const offs = [
    [-1, 0, 1.0], [1, 0, 1.0], [0, -1, 1.0], [0, 1, 1.0],
    [-1, -1, 0.707], [1, -1, 0.707], [-1, 1, 0.707], [1, 1, 0.707],
  ];
  for (let it = 0; it < 68; it++) {
    let changed = 0;
    for (let y = 1; y < H - 1; y++) {
      const row = y * W;
      for (let x = 1; x < W - 1; x++) {
        const i = row + x;
        if (valid[i]) continue;
        let r = 0, g = 0, b = 0, ds = 0, wSum = 0;
        for (let k = 0; k < 8; k++) {
          const [dx, dy, kw] = offs[k];
          const j = (y + dy) * W + (x + dx);
          if (valid[j]) {
            const wt = kw / (0.18 + curD[j]);
            r += curRgb[j * 3] * wt;
            g += curRgb[j * 3 + 1] * wt;
            b += curRgb[j * 3 + 2] * wt;
            ds += curD[j] * wt;
            wSum += wt;
          }
        }
        if (wSum > 0) {
          nextRgb[i * 3] = r / wSum;
          nextRgb[i * 3 + 1] = g / wSum;
          nextRgb[i * 3 + 2] = b / wSum;
          nextD[i] = ds / wSum;
          nextValid[i] = 1;
          changed++;
        }
      }
    }
    curRgb.set(nextRgb);
    curD.set(nextD);
    valid.set(nextValid);
    if (changed === 0) break;
  }

  // Softly blur only the synthesized inpainted regions for velvety seamless fill
  const rCh = new Float32Array(N), gCh = new Float32Array(N), bCh = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    rCh[i] = curRgb[i * 3]; gCh[i] = curRgb[i * 3 + 1]; bCh[i] = curRgb[i * 3 + 2];
  }
  const rBl = boxBlur(rCh, 4), gBl = boxBlur(gCh, 4), bBl = boxBlur(bCh, 4);
  const finalRgb = new Uint8Array(N * 3);
  for (let i = 0; i < N; i++) {
    const p = i * 3;
    if (maskDil[i]) {
      finalRgb[p] = photoRgb[p];
      finalRgb[p + 1] = photoRgb[p + 1];
      finalRgb[p + 2] = photoRgb[p + 2];
    } else {
      finalRgb[p] = Math.min(255, rBl[i]) | 0;
      finalRgb[p + 1] = Math.min(255, gBl[i]) | 0;
      finalRgb[p + 2] = Math.min(255, bBl[i]) | 0;
    }
  }
  const smoothOutD = boxBlur(curD, 4);
  return { bgRgb: finalRgb, bgDepth: smoothOutD };
}

console.log("Loading full-res source maps...");
const photoRgb = loadRGB(path.join(srcAssets, "photo.png"));
const pbrMaskRgb = loadRGB(path.join(srcAssets, "pbr_mask.png")); // G = billboard mask
const dPhys = unpackRG16(loadRGB(path.join(srcAssets, "depth_physical_rg16.png")));
const dPortRaw = unpackRG16(loadRGB(path.join(srcAssets, "depth_portal_rg16.png")));

// 1. Clean thin overhead power wires (y < 0.38) & top-right stray floating triangle (x > 0.82, y < 0.14)!
// An eroded floor with radius 5 removes thin 2-4px bright overhead wires while preserving solid architectural shapes!
const dPhysFloor5 = erodeDepth(dPhys, 5);
const dPhysFloor16 = erodeDepth(dPhys, 16);
for (let y = 0; y < H; y++) {
  const yn = y / H;
  for (let x = 0; x < W; x++) {
    const xn = x / W;
    const i = y * W + x;
    // Remove thin overhead power cable depth spikes across upper facade & right billboard top!
    if (yn < 0.37 && dPhys[i] - dPhysFloor5[i] > 0.11) {
      dPhys[i] = dPhysFloor5[i];
      dPortRaw[i] = Math.min(dPortRaw[i], dPhysFloor5[i]);
    }
    // Remove stray floating triangle wedge artifact at top-right corner (x > 0.82, y < 0.15)
    if (xn > 0.82 && yn < 0.15 && dPhys[i] - dPhysFloor16[i] > 0.08) {
      dPhys[i] = dPhysFloor16[i];
      dPortRaw[i] = dPhysFloor16[i];
    }
  }
}

// 2. Recalibrate GTA VI 3D Portal depth to a sculptural, cohesive diorama range (no cavernous detached black abyss!)
// Outside billboards = exact dPhys; inside billboards = smooth sculptural depth centered on facade plane!
const dPortClean = new Float32Array(N);
for (let i = 0; i < N; i++) {
  const bb = pbrMaskRgb[i * 3 + 1] / 255.0; // smooth billboard mask
  if (bb > 0.01) {
    // Remap raw portal depth [0.06..0.92] into sculptural [0.34..0.76] relative to wall!
    const t = Math.max(0, Math.min(1, (dPortRaw[i] - 0.06) / 0.86));
    const sculptural = 0.34 + t * 0.44;
    dPortClean[i] = dPhys[i] * (1 - bb) + sculptural * bb;
  } else {
    dPortClean[i] = dPhys[i];
  }
}

console.log("Building Depth-Aware LDI Inpainted Backplates (Physical & GTA VI Portal)...");
const bgPhys = buildInpaintedBackplate(photoRgb, dPhys, 36);
const bgPort = buildInpaintedBackplate(photoRgb, dPortClean, 36);

console.log("Saving cleaned depth maps, Turbo previews, and LDI backplates...");
saveRG16PNG(path.join(dstAssets, "depth_physical_rg16.png"), dPhys);
saveRG16PNG(path.join(dstAssets, "depth_portal_rg16.png"), dPortClean);
saveWebP(path.join(dstAssets, "depth_physical_turbo.webp"), turboRGB(dPhys), W, H, 90);
saveWebP(path.join(dstAssets, "depth_portal_turbo.webp"), turboRGB(dPortClean), W, H, 90);

// Compact 960x540 WebP for smooth LDI backplate textures (~120KB each!)
saveWebP(path.join(dstAssets, "bg_photo_phys.webp"), bgPhys.bgRgb, W, H, 84);
saveRG16PNG(path.join(dstAssets, "bg_depth_phys_rg16.png"), bgPhys.bgDepth);
saveWebP(path.join(dstAssets, "bg_photo_portal.webp"), bgPort.bgRgb, W, H, 84);
saveRG16PNG(path.join(dstAssets, "bg_depth_portal_rg16.png"), bgPort.bgDepth);

console.log("DONE! Clean depth + LDI backplates written to", dstAssets);
