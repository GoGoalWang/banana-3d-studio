# Banana3D Studio 🍌✨

**Drop 3 Maps (Photo + Depth + 3D Surface Normals) → Instant 120 FPS Interactive 3D Scene in Your Browser.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Banana3D%20Studio-38bdf8?style=for-the-badge)](https://gogoalwang.github.io/banana-3d-studio/)
[![WebGL2](https://img.shields.io/badge/Engine-Pure%20WebGL2%20GLSL%203.0-a855f7?style=for-the-badge)](#architecture)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero%20(100%25%20Client--Side)-34d399?style=for-the-badge)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-f43f8e?style=for-the-badge)](./LICENSE)

Inspired by Google DeepMind's **[Promptable Visual Perception with Nano Banana 3](https://aistudio.google.com/learn/visual-perception-with-nano-banana-3)**, **Banana3D Studio** turns any single 2D photograph + dense perception maps into a real-time interactive 3D G-Buffer playground — with **zero backend, zero npm build step, and 100% private client-side GPU rendering**.

👉 **在线体验 / Live App:** **https://gogoalwang.github.io/banana-3d-studio/**

---

## Visual Showcase

| 3D G-Buffer Card Merge Intro | Ray-Marched 3D Relighting & Shadows |
| :---: | :---: |
| ![3D G-Buffer Merge](docs/preview_merge.jpg) | ![Ray-Marched 3D Relighting](docs/preview_relight_torch.jpg) |

| Vice City Neon + Dual-Depth 3D Portal | Synchronized Dual 331K 3D Point Cloud |
| :---: | :---: |
| ![Vice City Neon Portal](docs/preview_vice_portal.jpg) | ![Dual 331K 3D Point Cloud](docs/preview_dual_pointcloud.jpg) |

| Drop Your Own 3 Maps (Auto-Routing + Auto Google Turbo Decoder) | Wangjing SOHO · Real-Time 3D Day ⇄ Night Sync Point Cloud |
| :---: | :---: |
| ![Upload 3 Maps Modal](docs/preview_upload.jpg) | ![Wangjing SOHO Day Night 3D](docs/preview_soho_daynight.jpg) |

---

## Key Features (核心亮点)

- **Drag & Drop Your Own 3 Maps (放进三张图，0.2 秒生成 3D)**
  - **Color Photo (`RGB`)**: Any resolution & aspect ratio (`16:9`, `4:3`, `1:1`, `9:16` vertical portrait).
  - **Depth Map (`Depth`)**: **Auto-detects & decodes** both **Grayscale depth** (Depth Anything V2, Depth Pro, Marigold, MiDaS) **AND Google Turbo / Rainbow RGB colormaps** directly from Nano Banana 3 / Google AI Studio!
  - **3D Surface Normals (`Normals`)**: Supports both **AI Studio / Nano Banana 3** and **OpenGL / Blender / DirectX** conventions with live 1-click `Flip X` / `Flip Y` toggles — or **auto-derives smooth camera-space normals from depth** if you only upload Photo + Depth.
  - **Smart Multi-File Auto-Router**: Drag 3 files at once anywhere onto the canvas and Banana3D Studio automatically classifies which file is Photo, Depth, and Normals.
  - **Optional Dual-Depth Portal & Semantic Mask**: Upload a 2nd depth map to recreate Nano Banana 3's *Through-Glass vs. First-Surface* or *Depicted Artwork vs. Flat Canvas* 3D morphing!

- **Real-Time WebGL2 PBR & Ray-Marched 3D Relighting**
  - **44-step Parallax Occlusion Mapping (POM)** with 6-step binary search for razor-sharp 2.5D depth parallax.
  - **48-step Screen-Space Ray-Marched Soft Shadows** with Interleaved Gradient Noise (IGN) dithering & true 3D depth-occluded light orb (scroll wheel moves the 3D light in front of or behind foreground objects!).
  - **Cook-Torrance GGX Microfacet Specular + 8-direction Horizon SSAO + Multi-tap Neon Bloom + ACES Filmic Tone Mapping**.
  - 6 built-in cinematic presets (`Museum Torch`, `Vice City Neon`, `Golden Hour`, `Midnight Cyber Rain`, `Daylight Studio`, `Hologram Scan`) + live color picker & double-click light pinning.

- **331,776-Point GPU Splat Cloud & Cliff-Filtered 3D Relief Mesh**
  - Golden-ratio sub-pixel jittered **331K 3D point cloud** with real-time flying-pixel discontinuity filtering.
  - **224K-triangle GPU-displaced 3D relief mesh** with per-cell & fragment-level depth-cliff tearing (zero rubber-sheet silhouette stretching!).
  - **Synchronized Dual Point Cloud Compare** mode: orbit two 3D reconstructions side-by-side with locked cameras.

- **One-Click Exports (Browser Native)**
  - **60 FPS WebM Video Recorder** (`● Record` / `● 录视频`)
  - **Binary `.PLY` 3D Point Cloud Exporter** (`⬇ Export .PLY` — open directly in Blender, MeshLab, CloudCompare, Unreal Engine, or SuperSplat!)
  - **HD PNG Snapshot** (`⬇ Snapshot`)

---

## How to Generate the 3 Maps with Nano Banana 3

Open [Google AI Studio](https://aistudio.google.com/), upload your photo, select `gemini-nano-banana-3`, and copy these prompts (also built into the app's **Upload 3 Maps** modal with 1-click copy):

1. **Grayscale Metric Depth Map:**
   > `Generate a pixel-aligned 1:1 grayscale metric depth map of this image. Encode depth strictly as smooth continuous monochrome grayscale (0-255): bright white (255) = closest to camera, pure black (0) = farthest from camera. Maintain exact pixel alignment, aspect ratio, and framing with zero cropping or shifting. Strip away all lighting, shadows, printed text, and photographic textures.`

2. **Camera-Space 3D Surface Normals:**
   > `Generate a camera-space 3D surface normal map aligned 1:1 with every pixel (+x right, +y up, +z toward viewer; R=(1-nx)/2*255, G=(1+ny)/2*255, B=(1+nz)/2*255): camera-facing (+Z) is light blue (128,128,255), left (-X) is pinkish red (255,128,128), right (+X) is teal (0,128,128), up (+Y) is light green (128,255,128), down (-Y) is purple (128,0,128), stripping away lighting, shadows, and textures.`

3. **Drag all 3 images into [Banana3D Studio](https://gogoalwang.github.io/banana-3d-studio/)!**

---

## Quick Start (Local Development)

Zero `npm install`, zero build toolchain — pure ES modules + WebGL2:

```bash
git clone https://github.com/GoGoalWang/banana-3d-studio.git
cd banana-3d-studio
python3 -m http.server 4174
# Open http://127.0.0.1:4174
```

---

## Architecture

| File | Responsibility |
| --- | --- |
| `index.html` | Studio viewport, floating HUD dock, and 3-Map Upload Modal |
| `shaders.js` | Pure GLSL ES 3.00 shaders (POM, 48-step ray-marched shadows, GGX PBR, 224K cliff-filtered mesh, 331K splat cloud, 3D merge cards) |
| `processor.js` | Client-side multi-file auto-classifier, inverse Google Turbo RGB LUT decoder, joint bilateral depth smoother, 16-bit RG packer, depth-to-normal fallback, binary `.PLY` exporter |
| `app.js` | WebGL2 renderer, universal-aspect camera & orbit controller, 60fps `MediaRecorder` video capture, live normal-hemisphere telemetry |
| `i18n.js` | Instant Chinese (`中文`) & English (`EN`) localization + Nano Banana 3 prompt library |
| `styles.css` | Dark obsidian glassmorphic viewport UI |

## License

MIT © 2026 Banana3D Studio
