// Universal-Aspect WebGL2 (GLSL ES 3.00) Shaders for Banana3D Studio
// Supports ANY image aspect ratio (16:9, 4:3, 1:1, 9:16), live normal convention flipping,
// 44-step Parallax Occlusion Mapping, 48-step Ray-Marched 3D Shadows, Cook-Torrance PBR,
// Neon Bloom, 224K Cliff-Filtered Relief Mesh, 331K Jittered Point Cloud, and 3D G-Buffer Merge Cards.

export const FULLSCREEN_VS = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vec2 p = POS[gl_VertexID];
  vUv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

export const RELIGHT_FS = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uPhoto;
uniform sampler2D uPhotoAlt;     // Night / Alternate photo for real-time 3D Day <-> Night morph!
uniform sampler2D uDepthPhys;    // R=hi8, G=lo8, B=edge
uniform sampler2D uDepthPortal;  // R=hi8, G=lo8, B=edge
uniform sampler2D uNormPhys;     // Camera-space surface normals
uniform sampler2D uNormPortal;   // Secondary / Portal surface normals
uniform sampler2D uPbrMask;      // R=emissive, G=portalMask, B=specular, A=foreground
uniform sampler2D uSemVis;       // Clean semantic visualization
uniform sampler2D uTurboPhys;
uniform sampler2D uTurboPortal;
uniform sampler2D uBgPhotoPhys;
uniform sampler2D uBgPhotoPortal;
uniform sampler2D uBgDepthPhys;
uniform sampler2D uBgDepthPortal;

uniform vec2 uResolution;
uniform float uAspect;           // Dynamic image width / height (supports portrait, square, ultrawide!)
uniform float uTime;
uniform float uPortalMorph;      // 0 = Primary Geometry, 1 = Secondary / Portal Geometry
uniform float uDayNight;         // 0 = Daytime Photo, 1 = Nighttime Photo (0 when single-photo scene)
uniform float uIsDayNightScene;  // 1.0 for Day-Night architectural scenes (pbr.a = sky mask, pbr.g = light trails)
uniform float uParallaxStrength; // 0..1.8
uniform vec2 uCamOffset;         // (-1..1, -1..1) smooth camera tilt/parallax offset
uniform float uZoom;             // 1.0..1.5
uniform float uFlipNormalX;      // +1.0 or -1.0 (instant AI Studio <-> OpenGL toggle)
uniform float uFlipNormalY;      // +1.0 or -1.0 (instant OpenGL <-> DirectX toggle)
uniform float uInvertDepth;      // 0.0 or 1.0 (instant white=near <-> black=near toggle)

// Lighting controls
uniform vec3 uLight0Pos;         // (u, v, closeness_z) where u,v in [0,1], z in [0, 1.4]
uniform vec3 uLight0Color;
uniform float uLight0Intensity;
uniform float uLight0Radius;

uniform vec3 uLight1Pos;
uniform vec3 uLight1Color;
uniform float uLight1Intensity;

uniform vec3 uLight2Pos;
uniform vec3 uLight2Color;
uniform float uLight2Intensity;

uniform vec3 uAmbientColor;
uniform float uAmbientStrength;
uniform float uShadowStrength;
uniform float uEmissiveBoost;
uniform float uSpecularBoost;
uniform float uAoStrength;
uniform float uExposure;
uniform float uShowLightOrb;

// Visualization / Inspector modes
// 0 = Relit 3D PBR, 1 = Original RGB, 2 = Depth Turbo, 3 = 3D Normals, 4 = Semantic Mask, 5 = PBR Channels
uniform int uViewMode;
uniform int uCompareMode;        // 0 = Off, 1 = Split Wipe, 2 = X-Ray Loupe
uniform int uCompareLayer;       // 1..5 layer shown on right side or inside loupe
uniform float uSplitX;           // 0..1
uniform vec2 uMouseUv;           // 0..1
uniform float uPortalPulse;      // 0..1 holographic transition shimmer

float unpackDepth(sampler2D tex, vec2 uv) {
  vec3 c = texture(tex, clamp(uv, 0.001, 0.999)).rgb;
  float d = (c.r * 255.0 * 256.0 + c.g * 255.0) / 65535.0;
  return mix(d, 1.0 - d, uInvertDepth);
}

// Bilinear-filtered 16-bit depth unpack (eliminates NEAREST pixel staircase artifacts in POM & shadows!)
float unpackDepthBilinear(sampler2D tex, vec2 uv) {
  vec2 sz = vec2(textureSize(tex, 0));
  vec2 p = clamp(uv, 0.001, 0.999) * sz - 0.5;
  vec2 f = fract(p);
  vec2 base = (floor(p) + 0.5) / sz;
  vec2 stepUv = 1.0 / sz;
  float d00 = unpackDepth(tex, base);
  float d10 = unpackDepth(tex, base + vec2(stepUv.x, 0.0));
  float d01 = unpackDepth(tex, base + vec2(0.0, stepUv.y));
  float d11 = unpackDepth(tex, base + stepUv);
  return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

float getDepth(vec2 uv) {
  float dp = unpackDepth(uDepthPhys, uv);
  float dq = unpackDepth(uDepthPortal, uv);
  return mix(dp, dq, uPortalMorph);
}

float getDepthSmooth(vec2 uv) {
  float dp = unpackDepthBilinear(uDepthPhys, uv);
  float dq = unpackDepthBilinear(uDepthPortal, uv);
  return mix(dp, dq, uPortalMorph);
}

vec3 decodeNormal(vec3 rgb) {
  vec3 v = rgb * 2.0 - 1.0;
  vec3 n = vec3(v.r * uFlipNormalX, v.g * uFlipNormalY, max(v.b, 0.08));
  return normalize(n);
}

vec3 getNormal(vec2 uv) {
  vec3 np = decodeNormal(texture(uNormPhys, uv).rgb);
  vec3 nq = decodeNormal(texture(uNormPortal, uv).rgb);
  return normalize(mix(np, nq, uPortalMorph));
}

// Universal aspect-aware 3D camera-space reconstruction (+X right, +Y up, +Z toward viewer)
vec3 toWorld3D(vec2 uv, float depth) {
  float normX = (uv.x - 0.5) * (uAspect >= 1.0 ? uAspect : 1.0);
  float normY = (0.5 - uv.y) * (uAspect >= 1.0 ? 1.0 : (1.0 / max(uAspect, 0.2)));
  float dist = mix(2.35, 0.72, depth);
  return vec3(vec2(normX, normY) * dist * 1.05, depth * 1.45);
}

// Clean 2-Layer LDI-Aware Parallax Occlusion Mapping (zero double-ghosting smears!)
vec3 parallaxRaymarchLDI(vec2 baseUv, vec2 camShift) {
  if (length(camShift) < 0.0001 || uParallaxStrength < 0.001) return vec3(baseUv, 0.0);
  const int STEPS = 36;
  vec2 aspectScale = uAspect >= 1.0 ? vec2(1.0 / uAspect, 1.0) * 1.25 : vec2(1.0, uAspect) * 1.25;
  vec2 maxOffset = camShift * 0.022 * uParallaxStrength * aspectScale;
  vec2 startUv = baseUv + maxOffset * 0.46;
  vec2 deltaUv = -maxOffset / float(STEPS);

  float prevRayH = 1.0;
  float prevSurfH = getDepthSmooth(startUv);
  vec2 currUv = startUv;
  float rayH = 1.0;
  float stepH = 1.0 / float(STEPS);

  for (int i = 0; i < STEPS; i++) {
    currUv += deltaUv;
    rayH -= stepH;
    float surfH = getDepthSmooth(currUv);
    if (surfH >= rayH) {
      vec2 loUv = currUv - deltaUv;
      vec2 hiUv = currUv;
      float loRay = prevRayH;
      float hiRay = rayH;
      for (int b = 0; b < 5; b++) {
        vec2 midUv = 0.5 * (loUv + hiUv);
        float midRay = 0.5 * (loRay + hiRay);
        if (getDepthSmooth(midUv) >= midRay) {
          hiUv = midUv; hiRay = midRay;
        } else {
          loUv = midUv; loRay = midRay;
        }
      }
      vec2 hitUv = clamp(0.5 * (loUv + hiUv), 0.002, 0.998);
      float cliffJump = abs(surfH - prevSurfH);
      float disocc = smoothstep(0.085, 0.20, cliffJump);
      return vec3(hitUv, disocc);
    }
    prevRayH = rayH;
    prevSurfH = surfH;
  }
  return vec3(clamp(baseUv - maxOffset * (getDepthSmooth(baseUv) - 0.54), 0.002, 0.998), 0.0);
}

// 48-Step Screen-Space Ray-Marched 3D Soft Shadows with IGN Noise Dithering
float raymarchShadow(vec2 uv, float surfDepth, vec3 lightPosUVZ, int steps) {
  if (uShadowStrength <= 0.001) return 1.0;
  vec2 deltaUV = lightPosUVZ.xy - uv;
  float dist2D = length(deltaUV);
  if (dist2D < 0.004) return 1.0;

  float lightZ = lightPosUVZ.z;
  float startBias = 0.012;
  float shadow = 1.0;
  float maxMarch = min(dist2D, 0.52);
  vec2 dirUV = deltaUV / dist2D;
  float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));

  for (int i = 1; i <= 48; i++) {
    if (i > steps) break;
    float t = (float(i) - 0.35 + jitter * 0.6) / float(steps);
    float fracDist = t * t * 0.65 + t * 0.35;
    vec2 sampleUV = uv + dirUV * (maxMarch * fracDist);
    if (sampleUV.x < 0.002 || sampleUV.x > 0.998 || sampleUV.y < 0.002 || sampleUV.y > 0.998) break;

    float rayZ = mix(surfDepth, lightZ, (maxMarch * fracDist) / max(dist2D, 0.001));
    float occluderZ = getDepthSmooth(sampleUV);
    float diff = occluderZ - (rayZ + startBias);
    if (diff > 0.0) {
      float penumbra = 0.024 + fracDist * 0.095;
      float block = smoothstep(0.0, penumbra, diff);
      float thicknessFade = 1.0 - smoothstep(0.38, 0.72, diff);
      shadow = min(shadow, 1.0 - block * (0.65 + 0.35 * thicknessFade));
      if (shadow < 0.05) break;
    }
  }
  return mix(1.0, shadow, uShadowStrength);
}

// 8-Direction Horizon SSAO
float computeSSAO(vec2 uv, float centerD) {
  if (uAoStrength <= 0.001) return 1.0;
  float occ = 0.0;
  vec2 texel = 1.0 / uResolution;
  const vec2 DIRS[8] = vec2[8](
    vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0),
    vec2(0.707, 0.707), vec2(-0.707, 0.707), vec2(0.707, -0.707), vec2(-0.707, -0.707)
  );
  for (int i = 0; i < 8; i++) {
    vec2 d = DIRS[i];
    float d1 = getDepth(uv + d * texel * 6.0) - centerD;
    float d2 = getDepth(uv + d * texel * 15.0) - centerD;
    occ += smoothstep(0.008, 0.085, d1) * (1.0 - smoothstep(0.18, 0.36, d1)) * 0.65;
    occ += smoothstep(0.014, 0.11, d2) * (1.0 - smoothstep(0.24, 0.45, d2)) * 0.35;
  }
  return clamp(1.0 - (occ / 8.0) * 1.15 * uAoStrength, 0.28, 1.0);
}

// Cook-Torrance GGX Microfacet PBR Point Light
vec3 evaluatePointLight(
  vec3 P, vec3 N, vec3 V, vec3 albedo, float roughness, float metalness,
  vec3 lightUVZ, vec3 lightCol, float intensity, float radiusScale, float shadowVal
) {
  if (intensity <= 0.001) return vec3(0.0);
  vec3 Lpos = toWorld3D(lightUVZ.xy, lightUVZ.z);
  vec3 toL = Lpos - P;
  float dist = length(toL);
  vec3 L = toL / max(dist, 0.0001);
  vec3 H = normalize(L + V);

  float dNorm = dist / max(radiusScale, 0.15);
  float atten = 1.0 / (1.0 + 1.35 * dNorm * dNorm + 0.35 * dNorm);

  float NdotL = max(dot(N, L), 0.0);
  float wrapDiff = max((dot(N, L) + 0.14) / 1.14, 0.0);
  float diffTerm = mix(NdotL, wrapDiff, 0.25);

  float a = max(0.08, roughness * roughness);
  float a2 = a * a;
  float NdotH = max(dot(N, H), 0.0);
  float NdotV = max(dot(N, V), 0.05);
  float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
  float D = a2 / (3.14159265 * denom * denom + 0.0001);
  vec3 F0 = mix(vec3(0.04), albedo, metalness);
  float VdotH = max(dot(V, H), 0.0);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
  float k = (roughness + 1.0);
  k = (k * k) * 0.125;
  float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
  vec3 spec = (D * F * G) / max(4.0 * NdotV * NdotL + 0.001, 0.001);
  spec = min(spec, vec3(3.5)) * uSpecularBoost;

  float rim = pow(1.0 - NdotV, 2.8) * smoothstep(-0.35, 0.15, -L.z) * 0.45;
  vec3 diffuse = (albedo / 3.14159265) * (1.0 - metalness * 0.6) * diffTerm;
  return (diffuse * 3.14159265 + spec * NdotL + albedo * rim) * lightCol * intensity * atten * shadowVal;
}

// Color-Preserving Multi-Tap Emissive Neon Bloom
vec3 computeNeonBloom(vec2 uv) {
  float nightGain = mix(1.0, smoothstep(0.15, 0.85, uDayNight), uIsDayNightScene);
  if (uEmissiveBoost * nightGain <= 0.01) return vec3(0.0);
  vec2 px = 1.0 / uResolution;
  vec3 bloom = vec3(0.0);
  float totalW = 0.0;
  const vec2 OFF[8] = vec2[8](
    vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0),
    vec2(0.7, 0.7), vec2(-0.7, 0.7), vec2(0.7, -0.7), vec2(-0.7, -0.7)
  );
  for (int ring = 1; ring <= 2; ring++) {
    float rad = ring == 1 ? 6.0 : 16.0;
    float w = ring == 1 ? 1.0 : 0.52;
    for (int i = 0; i < 8; i++) {
      vec2 suv = clamp(uv + OFF[i] * px * rad, 0.002, 0.998);
      vec4 pm = texture(uPbrMask, suv);
      float em = uIsDayNightScene > 0.5 ? pm.r : pm.r * mix(1.0, 0.38, pm.g);
      if (em > 0.14) {
        vec3 srcCol = mix(texture(uPhoto, suv).rgb, texture(uPhotoAlt, suv).rgb, uDayNight);
        vec3 col = pow(srcCol, vec3(2.1));
        bloom += col * em * w;
      }
      totalW += w;
    }
  }
  return min((bloom / totalW) * uEmissiveBoost * nightGain * 0.72, vec3(0.78));
}

// Official Google Turbo Colormap directly in GLSL (for live inverted depth preview!)
vec3 turboColor(float x) {
  x = clamp(x, 0.0, 1.0);
  float r = clamp(0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))), 0.0, 1.0);
  float g = clamp(0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))), 0.0, 1.0);
  float b = clamp(0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973)))), 0.0, 1.0);
  return vec3(r, g, b);
}

vec3 acesToneMap(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 renderLayer(int layer, vec2 uv, float disocc) {
  vec3 fgRgb = mix(texture(uPhoto, uv).rgb, texture(uPhotoAlt, uv).rgb, uDayNight);
  vec3 bgRgb = mix(texture(uBgPhotoPhys, uv).rgb, texture(uBgPhotoPortal, uv).rgb, max(uPortalMorph, uDayNight));
  vec3 albedoSRGB = mix(fgRgb, bgRgb, disocc * 0.85);
  if (layer == 1) return albedoSRGB;
  if (layer == 2) {
    if (uInvertDepth > 0.5) return turboColor(getDepthSmooth(uv));
    return mix(texture(uTurboPhys, uv).rgb, texture(uTurboPortal, uv).rgb, uPortalMorph);
  }
  if (layer == 3) {
    vec3 n = getNormal(uv);
    return vec3((1.0 + n.x) * 0.5, (1.0 + n.y) * 0.5, (1.0 + n.z) * 0.5);
  }
  if (layer == 4) {
    vec3 sem = texture(uSemVis, uv).rgb;
    return mix(albedoSRGB * 0.35, sem, 0.82);
  }
  if (layer == 5) {
    vec4 m = texture(uPbrMask, uv);
    return vec3(m.r * 1.0 + m.g * 0.55, m.r * 0.85 + m.a * 0.5, m.b * 1.0 + m.g * 0.4);
  }

  vec3 albedo = pow(albedoSRGB, vec3(2.2));
  float depth = getDepthSmooth(uv);
  vec3 N = getNormal(uv);
  vec4 pbr = texture(uPbrMask, uv);
  float emissive = pbr.r;
  float billboardMask = uIsDayNightScene > 0.5 ? 0.0 : pbr.g;
  float trailMask = uIsDayNightScene > 0.5 ? pbr.g : 0.0;
  float specMask = pbr.b;
  float skyMask = uIsDayNightScene > 0.5 ? smoothstep(0.35, 0.75, pbr.a) : 0.0;

  float roughness = clamp(mix(0.84, 0.16, specMask), 0.12, 0.92);
  float metalness = clamp(specMask * 0.58 - 0.08, 0.0, 0.68);

  vec3 P = toWorld3D(uv, depth);
  vec3 camPos = vec3(uCamOffset.x * 0.35, -uCamOffset.y * 0.25, 2.35);
  vec3 V = normalize(camPos - P);

  float ao = computeSSAO(uv, depth);
  float hemi = N.y * 0.5 + 0.5;
  vec3 skyFill = mix(uAmbientColor * 0.68, uAmbientColor * 1.22, hemi);
  vec3 color = albedo * skyFill * uAmbientStrength * ao;

  // Golden sunset warm transition glow around uDayNight = 0.5!
  if (uIsDayNightScene > 0.5) {
    float duskPeak = sin(clamp(uDayNight, 0.0, 1.0) * 3.14159265);
    float sunsetRim = max(dot(N, normalize(vec3(0.75, 0.28, 0.58))), 0.0);
    color += albedo * vec3(1.0, 0.46, 0.14) * duskPeak * (0.28 + 0.72 * sunsetRim) * (1.0 - skyMask);
  }

  float sh0 = raymarchShadow(uv, depth, uLight0Pos, 44);
  color += evaluatePointLight(P, N, V, albedo, roughness, metalness, uLight0Pos, uLight0Color, uLight0Intensity, uLight0Radius, sh0) * (1.0 - skyMask);

  float sh1 = uLight1Intensity > 0.05 ? raymarchShadow(uv, depth, uLight1Pos, 24) : 1.0;
  color += evaluatePointLight(P, N, V, albedo, roughness, metalness, uLight1Pos, uLight1Color, uLight1Intensity, 1.35, sh1) * (1.0 - skyMask);

  color += evaluatePointLight(P, N, V, albedo, roughness, metalness, uLight2Pos, uLight2Color, uLight2Intensity, 1.5, 1.0) * (1.0 - skyMask);

  // Night architectural LEDs + living flowing pulse along foreground car light trails!
  float nightGain = mix(1.0, smoothstep(0.18, 0.88, uDayNight), uIsDayNightScene);
  float trailFlow = 1.0 + 0.38 * sin(uv.x * 26.0 - uv.y * 14.0 - uTime * 3.8) * trailMask * nightGain;
  float emScale = mix(0.78, 0.34, billboardMask) * nightGain * trailFlow;
  vec3 vividAlbedo = mix(albedo, pow(albedoSRGB, vec3(2.45)) * 1.25, 0.45);
  color += vividAlbedo * emissive * uEmissiveBoost * emScale + computeNeonBloom(uv);

  // Keep natural crisp Day / Dusk / Blue-Hour sky luminous without artificial point-light darkening!
  if (skyMask > 0.01) {
    float duskPeak = sin(clamp(uDayNight, 0.0, 1.0) * 3.14159265);
    vec3 skyNat = albedo * mix(0.95, 0.88, uDayNight);
    skyNat += vec3(0.42, 0.14, 0.04) * duskPeak * smoothstep(0.15, 0.72, uv.y);
    color = mix(color, skyNat, skyMask);
  }

  if (uPortalPulse > 0.005) {
    float edge = smoothstep(0.05, 0.5, billboardMask) * (1.0 - smoothstep(0.5, 0.95, billboardMask));
    float scan = 0.5 + 0.5 * sin(uv.y * 140.0 - uTime * 9.0);
    vec3 holo = mix(vec3(0.0, 0.92, 1.0), vec3(1.0, 0.18, 0.68), scan);
    color += holo * (edge * 3.8 + billboardMask * 0.12 * scan) * uPortalPulse;
  }

  if (uShowLightOrb > 0.5 && uLight0Intensity > 0.05) {
    vec2 diffAspect = (uv - uLight0Pos.xy) * vec2(uAspect >= 1.0 ? uAspect : 1.0, uAspect >= 1.0 ? 1.0 : 1.0 / max(uAspect, 0.2));
    float dOrb = length(diffAspect);
    float lightInFront = smoothstep(-0.035, 0.035, uLight0Pos.z - depth);
    float core = exp(-dOrb * dOrb * 3400.0) * 3.2 * lightInFront;
    float halo = exp(-dOrb * 12.0) * 0.42 * mix(0.28, 1.0, lightInFront);
    color += uLight0Color * (core + halo) * min(uLight0Intensity * 0.5, 1.6);
  }

  color *= uExposure;
  color = acesToneMap(color);
  color = pow(color, vec3(1.0 / 2.2));
  return color;
}

void main() {
  float zoom = max(uZoom, 1.0 + uParallaxStrength * 0.042);
  vec2 zUv = (vUv - 0.5) / zoom + 0.5;
  vec3 pom = parallaxRaymarchLDI(zUv, uCamOffset);
  vec2 uv = pom.xy;
  float disocc = pom.z;

  vec3 col = renderLayer(uViewMode, uv, disocc);

  if (uCompareMode == 1) {
    if (vUv.x > uSplitX) col = renderLayer(uCompareLayer, uv, disocc);
    float line = smoothstep(0.0022, 0.0005, abs(vUv.x - uSplitX));
    col = mix(col, vec3(1.0), line * 0.9);
  } else if (uCompareMode == 2) {
    vec2 d = (vUv - uMouseUv) * vec2(uAspect >= 1.0 ? uAspect : 1.0, uAspect >= 1.0 ? 1.0 : 1.0 / max(uAspect, 0.2));
    float r = length(d);
    float radius = 0.21;
    if (r < radius) col = renderLayer(uCompareLayer, uv, disocc);
    float ring = smoothstep(0.0045, 0.001, abs(r - radius));
    col = mix(col, vec3(0.45, 0.92, 1.0), ring * 0.95);
  }

  outColor = vec4(col, 1.0);
}
`;

// =========================================================================
// SHADER 2: UNIVERSAL-ASPECT 3D RELIEF MESH (Cliff-Filtered Geometry)
// =========================================================================
export const MESH_VS = `#version 300 es
precision highp float;

in vec2 aUv;

uniform sampler2D uDepthPhys;
uniform sampler2D uDepthPortal;
uniform sampler2D uBgDepthPhys;
uniform sampler2D uBgDepthPortal;
uniform mat4 uMvp;
uniform float uAspect;
uniform float uPortalMorph;
uniform float uDepthScale;
uniform float uInvertDepth;
uniform float uIsBackplate;

out vec2 vUv;
out float vDepth;
out float vGradJump;
out vec3 vWorldPos;

float getD(vec2 uv) {
  vec2 cUv = clamp(uv, 0.001, 0.999);
  vec3 p = uIsBackplate > 0.5 ? texture(uBgDepthPhys, cUv).rgb : texture(uDepthPhys, cUv).rgb;
  vec3 q = uIsBackplate > 0.5 ? texture(uBgDepthPortal, cUv).rgb : texture(uDepthPortal, cUv).rgb;
  float dp = (p.r * 255.0 * 256.0 + p.g * 255.0) / 65535.0;
  float dq = (q.r * 255.0 * 256.0 + q.g * 255.0) / 65535.0;
  float d = mix(dp, dq, uPortalMorph);
  return mix(d, 1.0 - d, uInvertDepth);
}

void main() {
  vUv = aUv;
  float d = getD(aUv);
  vDepth = d;

  vec2 stepUv = vec2(1.0 / 448.0, 1.0 / 252.0);
  float maxJump = max(
    max(abs(d - getD(aUv + vec2(stepUv.x, 0.0))), abs(d - getD(aUv - vec2(stepUv.x, 0.0)))),
    max(abs(d - getD(aUv + vec2(0.0, stepUv.y))), abs(d - getD(aUv - vec2(0.0, stepUv.y))))
  );
  vGradJump = maxJump;

  float halfW = uAspect >= 1.0 ? min(uAspect, 2.2) : 1.0;
  float halfH = uAspect >= 1.0 ? 1.0 : min(1.0 / max(uAspect, 0.45), 1.65);
  float zDist = mix(3.1, 1.0, d);
  float zPos = (d - 0.5) * 1.25 * uDepthScale - (uIsBackplate > 0.5 ? 0.016 : 0.0);
  float spread = mix(1.0, zDist * 0.54, 0.38 * uDepthScale);
  vec3 pos = vec3(
    (aUv.x - 0.5) * 2.0 * halfW * spread,
    (0.5 - aUv.y) * 2.0 * halfH * spread,
    zPos
  );
  vWorldPos = pos;
  gl_Position = uMvp * vec4(pos, 1.0);
}
`;

export const MESH_FS = `#version 300 es
precision highp float;

in vec2 vUv;
in float vDepth;
in float vGradJump;
in vec3 vWorldPos;
out vec4 outColor;

uniform sampler2D uPhoto;
uniform sampler2D uPhotoAlt;
uniform sampler2D uBgPhotoPhys;
uniform sampler2D uBgPhotoPortal;
uniform sampler2D uNormPhys;
uniform sampler2D uNormPortal;
uniform sampler2D uPbrMask;
uniform sampler2D uTurboPhys;
uniform sampler2D uTurboPortal;
uniform sampler2D uSemVis;

uniform float uPortalMorph;
uniform float uDayNight;
uniform float uIsDayNightScene;
uniform float uEdgeCut;
uniform float uFlipNormalX;
uniform float uFlipNormalY;
uniform float uInvertDepth;
uniform float uIsBackplate;
uniform int uColorMode;
uniform vec3 uLightPos3D;
uniform vec3 uLightColor;
uniform float uLightIntensity;
uniform float uAmbient;
uniform float uEmissiveBoost;
uniform float uTime;
uniform float uScanline;

vec3 decodeN(vec3 rgb) {
  vec3 v = rgb * 2.0 - 1.0;
  return normalize(vec3(v.r * uFlipNormalX, v.g * uFlipNormalY, max(v.b, 0.08)));
}

vec3 turboColor(float x) {
  x = clamp(x, 0.0, 1.0);
  float r = clamp(0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))), 0.0, 1.0);
  float g = clamp(0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))), 0.0, 1.0);
  float b = clamp(0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973)))), 0.0, 1.0);
  return vec3(r, g, b);
}

void main() {
  if (uIsBackplate < 0.5) {
    float fragCliff = max(abs(dFdx(vDepth)), abs(dFdy(vDepth))) * 2.4;
    float cliffMetric = max(vGradJump, fragCliff);
    float threshold = mix(0.24, 0.022, uEdgeCut);
    if (uEdgeCut > 0.01 && cliffMetric > threshold) discard;
  }

  vec3 baseTex = uIsBackplate > 0.5
    ? mix(texture(uBgPhotoPhys, vUv).rgb, texture(uBgPhotoPortal, vUv).rgb, max(uPortalMorph, uDayNight))
    : mix(texture(uPhoto, vUv).rgb, texture(uPhotoAlt, vUv).rgb, uDayNight);

  vec3 col;
  if (uColorMode == 1) {
    col = baseTex;
  } else if (uColorMode == 2) {
    col = uInvertDepth > 0.5 ? turboColor(vDepth) : mix(texture(uTurboPhys, vUv).rgb, texture(uTurboPortal, vUv).rgb, uPortalMorph);
  } else if (uColorMode == 3) {
    vec3 n = normalize(mix(decodeN(texture(uNormPhys, vUv).rgb), decodeN(texture(uNormPortal, vUv).rgb), uPortalMorph));
    col = vec3((1.0 + n.x) * 0.5, (1.0 + n.y) * 0.5, (1.0 + n.z) * 0.5);
  } else if (uColorMode == 4) {
    col = texture(uSemVis, vUv).rgb;
  } else {
    vec3 albedo = pow(baseTex, vec3(2.2));
    vec3 N = normalize(mix(decodeN(texture(uNormPhys, vUv).rgb), decodeN(texture(uNormPortal, vUv).rgb), uPortalMorph));
    vec4 pbr = texture(uPbrMask, vUv);
    vec3 toL = uLightPos3D - vWorldPos;
    float dist = length(toL);
    vec3 L = toL / max(dist, 0.001);
    vec3 V = normalize(vec3(0.0, 0.0, 3.8) - vWorldPos);
    vec3 H = normalize(L + V);
    float atten = 1.0 / (1.0 + 0.24 * dist * dist);
    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, H), 0.0), mix(12.0, 96.0, pbr.b)) * (0.25 + pbr.b * 1.1);
    float skyMask = uIsDayNightScene > 0.5 ? smoothstep(0.35, 0.75, pbr.a) : 0.0;
    float nightGain = mix(1.0, smoothstep(0.18, 0.88, uDayNight), uIsDayNightScene);
    float emScale = mix(0.75, 0.32, uIsDayNightScene > 0.5 ? 0.0 : pbr.g) * nightGain;
    vec3 lit = albedo * (uAmbient + diff * uLightColor * uLightIntensity * atten * (1.0 - skyMask))
             + uLightColor * spec * uLightIntensity * atten * 0.55 * (1.0 - skyMask)
             + albedo * pbr.r * uEmissiveBoost * emScale;
    if (skyMask > 0.01) lit = mix(lit, albedo * 0.92, skyMask);
    lit = clamp((lit * (2.51 * lit + 0.03)) / (lit * (2.43 * lit + 0.59) + 0.14), 0.0, 1.0);
    col = pow(lit, vec3(1.0 / 2.2));
  }

  if (uScanline > 0.01) {
    float wave = smoothstep(0.92, 1.0, abs(sin(vDepth * 55.0 - uTime * 1.8)));
    col = mix(col, vec3(0.25, 0.92, 1.0), wave * 0.45 * uScanline);
  }
  outColor = vec4(col, 1.0);
}
`;

// =========================================================================
// SHADER 3: 331K JITTERED 3D POINT CLOUD SPLAT ENGINE
// =========================================================================
export const CLOUD_VS = `#version 300 es
precision highp float;

in vec2 aUv;

uniform sampler2D uPhoto;
uniform sampler2D uPhotoAlt;
uniform sampler2D uDepthPhys;
uniform sampler2D uDepthPortal;
uniform sampler2D uNormPhys;
uniform sampler2D uNormPortal;
uniform sampler2D uTurboPhys;
uniform sampler2D uTurboPortal;
uniform sampler2D uSemVis;
uniform sampler2D uPbrMask;

uniform mat4 uMvp;
uniform float uAspect;
uniform float uPortalMorph;
uniform float uDayNight;
uniform float uIsDayNightScene;
uniform float uDepthScale;
uniform float uPointSize;
uniform float uEdgeCut;
uniform float uFlipNormalX;
uniform float uFlipNormalY;
uniform float uInvertDepth;
uniform int uColorMode;
uniform vec3 uLightPos3D;
uniform vec3 uLightColor;
uniform float uLightIntensity;
uniform float uAmbient;
uniform float uEmissiveBoost;

out vec3 vColor;
out float vAlpha;

vec3 decodeN(vec3 rgb) {
  vec3 v = rgb * 2.0 - 1.0;
  return normalize(vec3(v.r * uFlipNormalX, v.g * uFlipNormalY, max(v.b, 0.08)));
}

float getD(vec2 uv) {
  vec3 p = texture(uDepthPhys, clamp(uv, 0.001, 0.999)).rgb;
  vec3 q = texture(uDepthPortal, clamp(uv, 0.001, 0.999)).rgb;
  float dp = (p.r * 255.0 * 256.0 + p.g * 255.0) / 65535.0;
  float dq = (q.r * 255.0 * 256.0 + q.g * 255.0) / 65535.0;
  float d = mix(dp, dq, uPortalMorph);
  return mix(d, 1.0 - d, uInvertDepth);
}

vec3 turboColor(float x) {
  x = clamp(x, 0.0, 1.0);
  float r = clamp(0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943)))), 0.0, 1.0);
  float g = clamp(0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604)))), 0.0, 1.0);
  float b = clamp(0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973)))), 0.0, 1.0);
  return vec3(r, g, b);
}

void main() {
  float d = getD(aUv);
  vec2 texel = vec2(1.0 / 640.0, 1.0 / 360.0);
  float maxJump = max(
    max(abs(d - getD(aUv + vec2(texel.x, 0.0))), abs(d - getD(aUv - vec2(texel.x, 0.0)))),
    max(abs(d - getD(aUv + vec2(0.0, texel.y))), abs(d - getD(aUv - vec2(0.0, texel.y))))
  );
  float cliffThresh = mix(0.28, 0.025, uEdgeCut);
  if (uEdgeCut > 0.01 && maxJump > cliffThresh) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    vAlpha = 0.0;
    vColor = vec3(0.0);
    return;
  }

  float halfW = uAspect >= 1.0 ? min(uAspect, 2.2) : 1.0;
  float halfH = uAspect >= 1.0 ? 1.0 : min(1.0 / max(uAspect, 0.45), 1.65);
  float zDist = mix(3.1, 1.0, d);
  float zPos = (d - 0.5) * 1.25 * uDepthScale;
  float spread = mix(1.0, zDist * 0.54, 0.38 * uDepthScale);
  vec3 pos = vec3(
    (aUv.x - 0.5) * 2.0 * halfW * spread,
    (0.5 - aUv.y) * 2.0 * halfH * spread,
    zPos
  );

  vec4 clip = uMvp * vec4(pos, 1.0);
  gl_Position = clip;
  float distCam = max(clip.w, 0.45);
  gl_PointSize = clamp((uPointSize * 4.5) / distCam, 2.0, 18.0);
  vAlpha = 1.0;

  vec3 photoCol = mix(texture(uPhoto, aUv).rgb, texture(uPhotoAlt, aUv).rgb, uDayNight);
  if (uColorMode == 1) {
    vColor = photoCol;
  } else if (uColorMode == 2) {
    vColor = uInvertDepth > 0.5 ? turboColor(d) : mix(texture(uTurboPhys, aUv).rgb, texture(uTurboPortal, aUv).rgb, uPortalMorph);
  } else if (uColorMode == 3) {
    vec3 n = normalize(mix(decodeN(texture(uNormPhys, aUv).rgb), decodeN(texture(uNormPortal, aUv).rgb), uPortalMorph));
    vColor = vec3((1.0 + n.x) * 0.5, (1.0 + n.y) * 0.5, (1.0 + n.z) * 0.5);
  } else if (uColorMode == 4) {
    vColor = texture(uSemVis, aUv).rgb;
  } else {
    vec3 albedo = pow(photoCol, vec3(2.2));
    vec3 N = normalize(mix(decodeN(texture(uNormPhys, aUv).rgb), decodeN(texture(uNormPortal, aUv).rgb), uPortalMorph));
    vec4 pbr = texture(uPbrMask, aUv);
    vec3 toL = uLightPos3D - pos;
    float dist = length(toL);
    vec3 L = toL / max(dist, 0.001);
    float diff = max(dot(N, L), 0.0);
    float atten = 1.0 / (1.0 + 0.22 * dist * dist);
    float skyMask = uIsDayNightScene > 0.5 ? smoothstep(0.35, 0.75, pbr.a) : 0.0;
    float nightGain = mix(1.0, smoothstep(0.18, 0.88, uDayNight), uIsDayNightScene);
    float emScale = mix(0.72, 0.3, uIsDayNightScene > 0.5 ? 0.0 : pbr.g) * nightGain;
    vec3 lit = albedo * (uAmbient + diff * uLightColor * uLightIntensity * atten * (1.0 - skyMask))
             + albedo * pbr.r * uEmissiveBoost * emScale;
    if (skyMask > 0.01) lit = mix(lit, albedo * 0.92, skyMask);
    lit = clamp((lit * (2.51 * lit + 0.03)) / (lit * (2.43 * lit + 0.59) + 0.14), 0.0, 1.0);
    vColor = pow(lit, vec3(1.0 / 2.2));
  }
}
`;

export const CLOUD_FS = `#version 300 es
precision highp float;
in vec3 vColor;
in float vAlpha;
out vec4 outColor;
void main() {
  if (vAlpha < 0.01) discard;
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  if (dot(c, c) > 1.0) discard;
  outColor = vec4(vColor, 1.0);
}
`;

// =========================================================================
// SHADER 4: FLOATING 3D G-BUFFER MERGE CARDS (Universal Aspect Ratio)
// =========================================================================
export const CARD_VS = `#version 300 es
precision highp float;
in vec2 aPos;
in vec2 aUv;
uniform mat4 uMvp;
uniform vec2 uCardHalfSize;
out vec2 vUv;
void main() {
  vUv = aUv;
  gl_Position = uMvp * vec4(aPos * uCardHalfSize, 0.0, 1.0);
}
`;

export const CARD_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uTex;
uniform float uAlpha;
uniform vec3 uBorderColor;
uniform float uAspect;

void main() {
  vec2 aspect = uAspect >= 1.0 ? vec2(uAspect, 1.0) : vec2(1.0, 1.0 / max(uAspect, 0.2));
  vec2 p = (vUv - 0.5) * aspect;
  vec2 halfSize = vec2(0.5) * aspect - vec2(0.032);
  vec2 q = abs(p) - halfSize;
  float dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - 0.032;
  if (dist > 0.002) discard;

  vec3 tex = texture(uTex, vUv).rgb;
  float border = smoothstep(-0.014, -0.001, dist);
  float sheen = smoothstep(0.85, 0.1, vUv.x + vUv.y * 0.6) * 0.08;
  vec3 col = mix(tex + sheen, uBorderColor, border * 0.82);
  float aa = smoothstep(0.002, -0.003, dist);
  outColor = vec4(col, aa * uAlpha);
}
`;
