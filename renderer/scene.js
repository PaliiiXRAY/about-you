import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';

const WIDTH = 1080;
const HEIGHT = 1920;

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function easeInOutSine(t) {
  t = clamp(t, 0, 1);
  return -(Math.cos(Math.PI * t) - 1) / 2;
}

function easeInOutCubic(t) {
  t = clamp(t, 0, 1);
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

// --- Load 60s Audio Analysis JSON ---
const analysisResp = await fetch('/audio/analysis_60s.json');
const analysis = await analysisResp.json();
const KICK_TIMES = analysis.kick_times || [];

function sampleAudio(t) {
  const idxFloat = clamp(t * analysis.fps, 0, analysis.n_frames - 1);
  const i0 = Math.floor(idxFloat);
  const i1 = Math.min(analysis.n_frames - 1, i0 + 1);
  const f = idxFloat - i0;
  const a = analysis.frames[i0];
  const b = analysis.frames[i1];
  const lerp = (k) => a[k] * (1 - f) + b[k] * f;

  let kickImp = 0;
  for (const kt of KICK_TIMES) {
    const dt = t - kt;
    if (dt >= 0 && dt < 0.45) {
      kickImp = Math.max(kickImp, Math.exp(-dt * 8.5));
    }
  }

  return {
    rms: lerp('rms_norm'),
    sub: lerp('sub_norm'),
    mid: lerp('mid_norm'),
    high: lerp('high_norm'),
    kickImp,
  };
}

// --- Renderer, Scene, Camera ---
const renderer = new THREE.WebGLRenderer({
  antialias: true,
  powerPreference: 'high-performance',
  preserveDrawingBuffer: true,
});
renderer.setSize(WIDTH, HEIGHT, false);
renderer.setPixelRatio(1);
renderer.toneMapping = THREE.NoToneMapping;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x030510);
scene.fog = new THREE.FogExp2(0x070918, 0.0075);

const camera = new THREE.PerspectiveCamera(44, WIDTH / HEIGHT, 0.1, 360);

// --- 1. Soft Moody Twilight Gradient & Misty Horizon Backdrop (Clean Gap) ---
const skyGeo = new THREE.PlaneGeometry(440, 340, 1, 1);
const skyMat = new THREE.ShaderMaterial({
  depthWrite: false,
  uniforms: {
    uTime: { value: 0 },
    uPhaseShift: { value: 0 },
    uWarmth: { value: 0 },
    uAudioGlow: { value: 0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    varying vec2 vUv;
    uniform float uTime;
    uniform float uPhaseShift;
    uniform float uWarmth;
    uniform float uAudioGlow;

    float hash(vec2 p) {
      return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
    }
    float noise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      float a = hash(i);
      float b = hash(i + vec2(1.0, 0.0));
      float c = hash(i + vec2(0.0, 1.0));
      float d = hash(i + vec2(1.0, 1.0));
      return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    }
    float fbm(vec2 p) {
      float v = 0.0;
      float amp = 0.5;
      for (int i = 0; i < 4; i++) {
        v += amp * noise(p);
        p *= 2.03;
        amp *= 0.5;
      }
      return v;
    }

    void main() {
      vec2 uv = vUv;

      // Soft twilight palette evolving gently across 60s
      vec3 zenith = vec3(0.010, 0.016, 0.052);
      vec3 twilightBlue = mix(vec3(0.036, 0.050, 0.135), vec3(0.055, 0.045, 0.145), uPhaseShift);
      vec3 mutedLavender = mix(vec3(0.145, 0.125, 0.285), vec3(0.220, 0.140, 0.305), uPhaseShift);
      vec3 horizonRose = mix(vec3(0.46, 0.25, 0.38), vec3(0.68, 0.34, 0.48), uWarmth);
      vec3 warmMist = vec3(0.82, 0.52, 0.62);
      vec3 abyss = vec3(0.014, 0.016, 0.044);

      float hY = 0.504;
      float dy = uv.y - hY;

      vec3 col = mix(twilightBlue, zenith, smoothstep(0.018, 0.24, dy));
      float lavBand = exp(-pow((dy - 0.025) / 0.065, 2.0));
      col = mix(col, mutedLavender, lavBand * 0.72);

      // Soft, restrained horizon glow (never clipping to harsh white)
      float cx = (uv.x - 0.5) * 1.35;
      float coreBand = exp(-pow(dy / 0.018, 2.0)) * exp(-cx * cx * 1.15);
      float wideGlow = exp(-pow(dy / 0.055, 2.0)) * 0.38;
      float audioMod = 1.0 + uAudioGlow * 0.22;

      col += horizonRose * wideGlow * audioMod;
      col += warmMist * coreBand * (0.34 + uWarmth * 0.18) * audioMod;

      // Silky slow-drifting nocturnal mist across the horizon & chasm
      float mist1 = fbm(vec2(uv.x * 4.2 + uTime * 0.012, uv.y * 7.5 - uTime * 0.005));
      float mist2 = fbm(vec2(uv.x * 7.0 - uTime * 0.015, uv.y * 11.0 + 2.7));
      float mistMask = exp(-pow(dy / 0.085, 2.0));
      col += vec3(0.18, 0.14, 0.32) * mist1 * mistMask * 0.36;
      col += vec3(0.44, 0.24, 0.38) * mist2 * mistMask * (0.14 + uWarmth * 0.10);

      // Deep quiet twilight abyss below the cliffs
      col = mix(col, abyss, smoothstep(-0.008, -0.075, dy));

      gl_FragColor = vec4(col, 1.0);
    }
  `,
});
const skyMesh = new THREE.Mesh(skyGeo, skyMat);
skyMesh.position.set(0, 1.0, -115);
scene.add(skyMesh);

// --- 2. Soft Organic Horizon Layer (pure gradient mist, no hard polygon wedges) ---
// Kept intentionally clean so the gap feels vast, quiet, and uninterrupted.

// --- 3. Soft Drifting Mist Ribbons in the Quiet Gap ---
const fogPlanes = [];
const fogPlaneProto = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  blending: THREE.AdditiveBlending,
  uniforms: {
    uTime: { value: 0 },
    uColorA: { value: new THREE.Color(0x3a2e68) },
    uColorB: { value: new THREE.Color(0x9e5478) },
    uAlpha: { value: 0.055 },
    uSeed: { value: 0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    varying vec2 vUv;
    uniform float uTime;
    uniform vec3 uColorA;
    uniform vec3 uColorB;
    uniform float uAlpha;
    uniform float uSeed;

    float hash(vec2 p) { return fract(sin(dot(p, vec2(41.3, 289.1))) * 43758.5453); }
    float noise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
                 mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
    }
    void main() {
      float n = noise(vec2(vUv.x * 3.8 + uTime * 0.032 + uSeed, vUv.y * 2.8));
      float n2 = noise(vec2(vUv.x * 6.5 - uTime * 0.022, vUv.y * 4.5 + uSeed));
      vec2 c = (vUv - 0.5) * 2.0;
      float radial = smoothstep(1.0, 0.16, length(c));
      float d = (n * 0.6 + n2 * 0.4) * radial * radial;
      vec3 col = mix(uColorA, uColorB, smoothstep(0.3, 0.8, n2));
      gl_FragColor = vec4(col, d * uAlpha);
    }
  `,
});

for (const cfg of [
  { z: -48, y: -2.0, w: 150, h: 20, alpha: 0.075, seed: 1.4 },
  { z: -24, y: -4.4, w: 115, h: 16, alpha: 0.060, seed: 5.2 },
  { z: -8, y: -6.5, w: 90, h: 14, alpha: 0.045, seed: 9.1 },
]) {
  const mat = fogPlaneProto.clone();
  mat.uniforms.uAlpha.value = cfg.alpha;
  mat.uniforms.uSeed.value = cfg.seed;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(cfg.w, cfg.h), mat);
  mesh.position.set(0, cfg.y, cfg.z);
  scene.add(mesh);
  fogPlanes.push(mesh);
}

// --- 4. Solid Black Shadow Cliff Platforms ---
const BLACK_SILHOUETTE_MAT = new THREE.MeshBasicMaterial({ color: 0x020206 });

function createCliffPlatform(side) {
  const group = new THREE.Group();
  const rng = mulberry32(side < 0 ? 301 : 602);

  const slab = new THREE.Mesh(new THREE.BoxGeometry(20, 1.2, 6.4), BLACK_SILHOUETTE_MAT);
  slab.position.set(side * 18.6, -0.6, 0.0);
  group.add(slab);

  const pillar = new THREE.Mesh(new THREE.BoxGeometry(19.4, 28, 5.6), BLACK_SILHOUETTE_MAT);
  pillar.position.set(side * 18.8, -14.6, -0.1);
  group.add(pillar);

  for (let i = 0; i < 10; i++) {
    const w = 1.6 + rng() * 3.4;
    const h = 0.8 + rng() * 4.8;
    const d = 1.8 + rng() * 3.8;
    const block = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), BLACK_SILHOUETTE_MAT);
    block.position.set(
      side * (9.3 + rng() * 7.5),
      -0.7 - rng() * 12.0,
      (rng() - 0.5) * 4.2
    );
    block.rotation.z = (rng() - 0.5) * 0.12;
    group.add(block);
  }

  return group;
}

scene.add(createCliffPlatform(-1));
scene.add(createCliffPlatform(+1));

// --- 5. Solid Black Shadow Silhouettes: Seated Girl (Left) & Standing Guy (Right) ---
function createSeatedGirlSilhouette() {
  const root = new THREE.Group();
  root.position.set(-9.12, 0.0, 0.15);

  const torsoGroup = new THREE.Group();
  torsoGroup.position.set(0, 0.25, 0);
  torsoGroup.rotation.z = -0.12;
  root.add(torsoGroup);

  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.135, 0.44, 8, 14), BLACK_SILHOUETTE_MAT);
  torso.position.set(0, 0.28, 0);
  torsoGroup.add(torso);

  const skirt = new THREE.Mesh(new THREE.ConeGeometry(0.24, 0.34, 14), BLACK_SILHOUETTE_MAT);
  skirt.position.set(0.03, 0.06, 0);
  torsoGroup.add(skirt);

  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.052, 0.13, 10), BLACK_SILHOUETTE_MAT);
  neck.position.set(0.02, 0.58, 0);
  torsoGroup.add(neck);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.135, 18, 18), BLACK_SILHOUETTE_MAT);
  head.scale.set(0.95, 1.07, 0.94);
  head.position.set(0.04, 0.72, 0);
  torsoGroup.add(head);

  // Soft curved hair locks swaying gently in the twilight breeze
  const hairStrands = [];
  for (let i = 0; i < 9; i++) {
    const strandRoot = new THREE.Group();
    strandRoot.position.set(-0.04 - (i % 3) * 0.02, 0.76 - i * 0.012, ((i - 4) / 4.5) * 0.10);
    strandRoot.rotation.z = -0.18 - (i % 3) * 0.07;

    const seg1 = new THREE.Mesh(new THREE.CapsuleGeometry(0.032, 0.22, 4, 8), BLACK_SILHOUETTE_MAT);
    seg1.position.set(0, -0.11, 0);
    strandRoot.add(seg1);

    const tipGroup = new THREE.Group();
    tipGroup.position.set(0, -0.22, 0);
    tipGroup.rotation.z = -0.14;
    const seg2 = new THREE.Mesh(new THREE.ConeGeometry(0.032, 0.28 + (i % 3) * 0.07, 6), BLACK_SILHOUETTE_MAT);
    seg2.rotation.z = Math.PI;
    seg2.position.set(0, -0.14, 0);
    tipGroup.add(seg2);
    strandRoot.add(tipGroup);

    torsoGroup.add(strandRoot);
    hairStrands.push({
      root: strandRoot,
      tip: tipGroup,
      baseRotZ: strandRoot.rotation.z,
      phase: i * 0.72,
    });
  }

  for (const zOff of [-0.075, 0.075]) {
    const thigh = new THREE.Mesh(new THREE.CapsuleGeometry(0.062, 0.34, 6, 10), BLACK_SILHOUETTE_MAT);
    thigh.rotation.z = -Math.PI * 0.46;
    thigh.position.set(0.24, 0.07, zOff);
    root.add(thigh);

    const shin = new THREE.Mesh(new THREE.CapsuleGeometry(0.048, 0.38, 6, 10), BLACK_SILHOUETTE_MAT);
    shin.rotation.z = 0.12;
    shin.position.set(0.47, -0.18, zOff);
    root.add(shin);
  }

  const backArm = new THREE.Mesh(new THREE.CapsuleGeometry(0.040, 0.40, 6, 10), BLACK_SILHOUETTE_MAT);
  backArm.position.set(-0.14, 0.24, -0.11);
  backArm.rotation.z = -0.52;
  root.add(backArm);

  const frontArm = new THREE.Mesh(new THREE.CapsuleGeometry(0.040, 0.38, 6, 10), BLACK_SILHOUETTE_MAT);
  frontArm.position.set(0.18, 0.34, 0.11);
  frontArm.rotation.z = 0.65;
  root.add(frontArm);

  return { root, torsoGroup, hairStrands };
}

function createStandingGuySilhouette() {
  const root = new THREE.Group();
  root.position.set(9.12, 0.0, 0.15);

  for (const zOff of [-0.08, 0.08]) {
    const leg = new THREE.Mesh(new THREE.CapsuleGeometry(0.068, 0.82, 6, 10), BLACK_SILHOUETTE_MAT);
    leg.position.set(0, 0.45, zOff);
    root.add(leg);
  }

  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.165, 0.58, 8, 14), BLACK_SILHOUETTE_MAT);
  torso.position.set(0, 1.15, 0);
  root.add(torso);

  const coatSkirt = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.24, 0.62, 12), BLACK_SILHOUETTE_MAT);
  coatSkirt.position.set(0.02, 0.75, 0);
  root.add(coatSkirt);

  const coatTail = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.48, 0.22), BLACK_SILHOUETTE_MAT);
  coatTail.position.set(0.12, 0.68, 0);
  coatTail.rotation.z = 0.14;
  root.add(coatTail);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.145, 18, 18), BLACK_SILHOUETTE_MAT);
  head.scale.set(0.95, 1.08, 0.94);
  head.position.set(-0.02, 1.66, 0);
  root.add(head);

  return { root, coatTail };
}

const girl = createSeatedGirlSilhouette();
const guy = createStandingGuySilhouette();
scene.add(girl.root);
scene.add(guy.root);

// --- 6. Quiet Nocturnal Sky Stars & Sparse Whisper Dust ---
function createMinimalAtmosphere() {
  const rng = mulberry32(4242);

  // Sparse high-sky stars (quiet nocturnal atmosphere)
  const starCount = 240;
  const starPos = new Float32Array(starCount * 3);
  const starSeed = new Float32Array(starCount);
  for (let i = 0; i < starCount; i++) {
    starPos[i * 3 + 0] = (rng() - 0.5) * 210.0;
    starPos[i * 3 + 1] = 3.5 + rng() * 82.0;
    starPos[i * 3 + 2] = -102.0 - rng() * 10.0;
    starSeed[i] = rng() * 6.283;
  }
  const sGeo = new THREE.BufferGeometry();
  sGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
  sGeo.setAttribute('aSeed', new THREE.BufferAttribute(starSeed, 1));
  const sMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: { uTime: { value: 0 } },
    vertexShader: `
      attribute float aSeed;
      varying float vTwinkle;
      uniform float uTime;
      void main() {
        vTwinkle = 0.35 + 0.65 * sin(uTime * 1.1 + aSeed);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = 2.4;
      }
    `,
    fragmentShader: `
      varying float vTwinkle;
      void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        if (d > 1.0) discard;
        float a = exp(-d * d * 3.8) * vTwinkle * 0.68;
        gl_FragColor = vec4(0.88, 0.86, 1.0, a);
      }
    `,
  });
  scene.add(new THREE.Points(sGeo, sMat));

  // Only 90 ultra-subtle slow-drifting nocturnal motes (keeps the gap clean & quiet)
  const count = 90;
  const positions = new Float32Array(count * 3);
  const seeds = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    const nearGirl = i < 28;
    positions[i * 3 + 0] = nearGirl ? -12.0 + rng() * 6.0 : (rng() - 0.5) * 28.0;
    positions[i * 3 + 1] = nearGirl ? -0.8 + rng() * 4.2 : -6.0 + rng() * 14.0;
    positions[i * 3 + 2] = nearGirl ? -2.5 + rng() * 5.0 : -35.0 + rng() * 52.0;
    seeds[i * 2 + 0] = rng() * 6.283;
    seeds[i * 2 + 1] = 0.6 + rng() * 0.9;
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  pGeo.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 2));
  const pMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: { uTime: { value: 0 } },
    vertexShader: `
      attribute vec2 aSeed;
      varying float vAlpha;
      uniform float uTime;
      void main() {
        vec3 pos = position;
        float ph = aSeed.x;
        float spd = aSeed.y;
        pos.x = mod(pos.x + uTime * 0.16 * spd + 14.0, 28.0) - 14.0;
        pos.y += sin(uTime * 0.45 * spd + ph) * 0.25;
        vec4 mv = modelViewMatrix * vec4(pos, 1.0);
        gl_Position = projectionMatrix * mv;
        float dist = max(1.0, -mv.z);
        gl_PointSize = clamp((16.0 * spd) / dist, 1.2, 7.0);
        vAlpha = (0.14 + 0.12 * sin(uTime * 0.9 + ph)) * smoothstep(85.0, 15.0, dist);
      }
    `,
    fragmentShader: `
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        if (d > 1.0) discard;
        gl_FragColor = vec4(0.95, 0.80, 0.90, exp(-d * d * 4.5) * vAlpha);
      }
    `,
  });
  scene.add(new THREE.Points(pGeo, pMat));

  return { sMat, pMat };
}
const atmosphere = createMinimalAtmosphere();

// --- 7. Post-Processing: Gentle Filmic Bloom, Warm Halation, 35mm Grain, Vignette & Fade ---
const renderTarget = new THREE.WebGLRenderTarget(WIDTH, HEIGHT, {
  type: THREE.HalfFloatType,
  samples: 4,
});
const composer = new EffectComposer(renderer, renderTarget);
composer.addPass(new RenderPass(scene, camera));

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(WIDTH, HEIGHT),
  0.28,
  0.50,
  0.74
);
composer.addPass(bloomPass);

const FilmPostShader = {
  uniforms: {
    tDiffuse: { value: null },
    uFrame: { value: 0 },
    uHalation: { value: 0.12 },
    uGrain: { value: 0.032 },
    uVignette: { value: 0.62 },
    uFade: { value: 1.0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uFrame;
    uniform float uHalation;
    uniform float uGrain;
    uniform float uVignette;
    uniform float uFade;
    varying vec2 vUv;

    float rand(vec2 co) {
      return fract(sin(dot(co, vec2(12.9898, 78.233))) * 43758.5453);
    }

    vec3 acesFilm(vec3 x) {
      return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    }

    void main() {
      vec2 dir = vUv - 0.5;
      float dist = length(dir);
      vec3 col = texture2D(tDiffuse, vUv).rgb;

      // Subtle warm film halation around horizon glow
      vec3 blurSample = (
        texture2D(tDiffuse, vUv + vec2(0.004, 0.002)).rgb +
        texture2D(tDiffuse, vUv - vec2(0.004, 0.002)).rgb +
        texture2D(tDiffuse, vUv + vec2(0.002, -0.004)).rgb +
        texture2D(tDiffuse, vUv - vec2(0.002, -0.004)).rgb
      ) * 0.25;
      float luma = dot(blurSample, vec3(0.2126, 0.7152, 0.0722));
      float halMask = smoothstep(0.55, 1.15, luma);
      col += vec3(0.95, 0.42, 0.56) * halMask * uHalation;

      col = acesFilm(col * 1.06);
      col = pow(col, vec3(1.0 / 2.2));

      float gNoise = rand(vUv * vec2(1080.0, 1920.0) + vec2(uFrame * 17.13, uFrame * 43.7)) - 0.5;
      col += gNoise * uGrain * (0.65 + 0.45 * (1.0 - dist));

      float vig = smoothstep(0.96, 0.28, dist * (1.0 + uVignette * 0.42));
      col *= mix(0.28, 1.0, vig);

      // Smooth fade-in / fade-out
      col *= uFade;

      gl_FragColor = vec4(col, 1.0);
    }
  `,
};
const postPass = new ShaderPass(FilmPostShader);
composer.addPass(postPass);

const titleOverlay = document.getElementById('title-overlay');
const lyricOverlay = document.getElementById('lyric-overlay');
const lyricMain = document.getElementById('lyric-main');
const lyricAccent = document.getElementById('lyric-accent');

// Exact lyric cues matched to audio/reel_60s.wav vocal profile:
// 0:00-0:20.1 = track 43.90s-64.09s (Verse 1 opening)
// 0:20.1-1:00.0 = track 183.75s-223.56s (Bridge -> Final Refrain)
const LYRIC_CUES = [
  {
    start: 0.35,
    end: 8.40,
    fadeIn: 0.65,
    fadeOut: 0.75,
    main: 'I know a place...',
    accent: '',
  },
  {
    start: 9.80,
    end: 18.80,
    fadeIn: 0.70,
    fadeOut: 0.85,
    main: 'It\u2019s somewhere I go when I need to remember your face',
    accent: '',
  },
  {
    start: 20.15,
    end: 26.20,
    fadeIn: 0.55,
    fadeOut: 0.60,
    main: 'And there was something \u2019bout you',
    accent: 'that now I can\u2019t remember',
    accentStart: 22.8,
    accentFadeIn: 0.55,
  },
  {
    start: 26.40,
    end: 31.65,
    fadeIn: 0.50,
    fadeOut: 0.50,
    main: 'It\u2019s the same damn thing',
    accent: 'that made my heart surrender',
    accentStart: 28.7,
    accentFadeIn: 0.50,
  },
  {
    start: 31.85,
    end: 34.45,
    fadeIn: 0.35,
    fadeOut: 0.35,
    main: 'And I miss you on a train',
    accent: '',
  },
  {
    start: 34.55,
    end: 37.05,
    fadeIn: 0.35,
    fadeOut: 0.35,
    main: 'I miss you in the morning',
    accent: '',
  },
  {
    start: 37.15,
    end: 40.55,
    fadeIn: 0.35,
    fadeOut: 0.45,
    main: 'I never know what to think about',
    accent: '',
  },
  {
    start: 40.70,
    end: 45.25,
    fadeIn: 0.45,
    fadeOut: 0.45,
    main: 'I think about you',
    accent: '(don\u2019t let go)',
    accentStart: 43.9,
    accentFadeIn: 0.40,
  },
  {
    start: 45.40,
    end: 50.45,
    fadeIn: 0.45,
    fadeOut: 0.45,
    main: 'About you',
    accent: '(don\u2019t let go)',
    accentStart: 48.8,
    accentFadeIn: 0.40,
  },
  {
    start: 50.65,
    end: 58.95,
    fadeIn: 0.45,
    fadeOut: 1.25,
    main: 'Do you think I have forgotten',
    accent: 'about you?',
    accentStart: 55.25,
    accentFadeIn: 0.50,
  },
];

function updateLyrics(t, aud) {
  let active = null;
  for (const cue of LYRIC_CUES) {
    if (t >= cue.start && t <= cue.end) {
      active = cue;
      break;
    }
  }

  if (!active) {
    lyricOverlay.style.opacity = '0';
    return;
  }

  const inAlpha = smoothstep(active.start, active.start + active.fadeIn, t);
  const outAlpha = 1.0 - smoothstep(active.end - active.fadeOut, active.end, t);
  const alpha = clamp(inAlpha * outAlpha, 0, 1);

  const dur = active.end - active.start;
  const prog = clamp((t - active.start) / dur, 0, 1);
  const driftY = (1.0 - inAlpha) * 8.0 - (1.0 - outAlpha) * 6.0 - prog * 3.0;
  const scale = 1.0 + aud.kickImp * 0.012;

  lyricMain.textContent = active.main;
  lyricOverlay.style.opacity = (alpha * 0.94).toFixed(4);
  lyricOverlay.style.transform = `translateY(${driftY.toFixed(2)}px) scale(${scale.toFixed(4)})`;

  const glowBlur = 16 + aud.mid * 10 + aud.kickImp * 8;
  const glowAlpha = 0.45 + aud.mid * 0.18;
  lyricOverlay.style.textShadow =
    `0 0 ${glowBlur.toFixed(1)}px rgba(255, 236, 246, ${glowAlpha.toFixed(2)}), ` +
    `0 0 ${(glowBlur * 2.1).toFixed(1)}px rgba(212, 134, 182, ${(glowAlpha * 0.78).toFixed(2)}), ` +
    `0 2px 14px rgba(4, 5, 16, 0.9)`;

  if (active.accent) {
    lyricAccent.textContent = active.accent;
    const accIn = smoothstep(active.accentStart, active.accentStart + active.accentFadeIn, t);
    lyricAccent.style.opacity = accIn.toFixed(4);
    lyricAccent.style.transform = `translateY(${((1.0 - accIn) * 6.0).toFixed(2)}px)`;
  } else {
    lyricAccent.textContent = '';
    lyricAccent.style.opacity = '0';
  }
}

// --- 60-Second Camera & Atmosphere Choreography ---
function updateSceneAtFrame(frameIdx) {
  const t = frameIdx / analysis.fps;
  const aud = sampleAudio(t);

  let camX, camY, camZ, lookX, lookY;

  if (t < 10.0) {
    // 0:00 - 0:10: Close on girl silhouette with slow gentle drift
    const p = easeInOutSine(t / 10.0);
    camX = THREE.MathUtils.lerp(-8.48, -8.32, p) + Math.sin(t * 0.45) * 0.04;
    camY = THREE.MathUtils.lerp(1.42, 1.48, p) + Math.sin(t * 0.35) * 0.025;
    camZ = THREE.MathUtils.lerp(6.85, 8.35, p);
    lookX = THREE.MathUtils.lerp(-8.88, -8.72, p);
    lookY = THREE.MathUtils.lerp(0.68, 0.65, p);
  } else if (t < 34.0) {
    // 0:10 - 0:34: Smooth pull-back opening the wide quiet gap
    const p = easeInOutCubic((t - 10.0) / 24.0);
    camX = THREE.MathUtils.lerp(-8.32, -3.10, p);
    camY = THREE.MathUtils.lerp(1.48, 1.95, p);
    camZ = THREE.MathUtils.lerp(8.35, 31.50, p);
    lookX = THREE.MathUtils.lerp(-8.72, -2.65, p);
    lookY = THREE.MathUtils.lerp(0.65, 0.25, p);
  } else if (t < 54.0) {
    // 0:34 - 0:54: Gradual wider pull + reveal of opposite edge & guy silhouette
    const p = easeInOutCubic((t - 34.0) / 20.0);
    camX = THREE.MathUtils.lerp(-3.10, 0.0, p);
    camY = THREE.MathUtils.lerp(1.95, 2.30, p);
    camZ = THREE.MathUtils.lerp(31.50, 54.20, p);
    lookX = THREE.MathUtils.lerp(-2.65, 0.0, p);
    lookY = THREE.MathUtils.lerp(0.25, 0.15, p);
  } else {
    // 0:54 - 1:00: Hold wide frame cleanly showing both distant silhouettes
    const p = easeInOutSine((t - 54.0) / 6.0);
    camX = 0.0;
    camY = 2.30;
    camZ = THREE.MathUtils.lerp(54.20, 55.60, p);
    lookX = 0.0;
    lookY = 0.15;
  }

  camera.position.set(camX, camY, camZ);
  camera.lookAt(lookX, lookY, 0);

  // Subtle silhouette wind animation
  girl.torsoGroup.rotation.z = -0.12 + Math.sin(t * 1.2) * 0.014;
  for (const s of girl.hairStrands) {
    const wave = Math.sin(t * 2.6 + s.phase) * (0.055 + aud.mid * 0.04);
    s.root.rotation.z = s.baseRotZ + wave;
    s.tip.rotation.z = -0.14 + Math.sin(t * 3.6 + s.phase - 0.8) * 0.065;
  }
  guy.coatTail.rotation.z = 0.14 + Math.sin(t * 2.2) * 0.045;

  // Soft tonal lighting shifts across the 60s arc
  skyMat.uniforms.uTime.value = t;
  skyMat.uniforms.uPhaseShift.value = smoothstep(10.0, 48.0, t);
  skyMat.uniforms.uWarmth.value = smoothstep(20.0, 54.0, t);
  skyMat.uniforms.uAudioGlow.value = aud.rms * 0.65 + aud.kickImp * 0.35;

  for (const fp of fogPlanes) {
    fp.material.uniforms.uTime.value = t;
  }
  atmosphere.sMat.uniforms.uTime.value = t;
  atmosphere.pMat.uniforms.uTime.value = t;

  bloomPass.strength = 0.26 + aud.mid * 0.10 + aud.kickImp * 0.06;
  postPass.uniforms.uFrame.value = frameIdx;

  // Clean fade-in (0.0-0.6s) and fade-out (58.1-60.0s)
  const fadeIn = smoothstep(0.0, 0.6, t);
  const fadeOut = 1.0 - smoothstep(58.1, 60.0, t);
  postPass.uniforms.uFade.value = fadeIn * fadeOut;

  // Subtle title card during final refrain (40.8s - 58.6s)
  let titleAlpha = 0;
  if (t >= 40.8 && t < 58.8) {
    const tIn = smoothstep(40.8, 42.6, t);
    const tOut = 1.0 - smoothstep(57.0, 58.8, t);
    titleAlpha = tIn * tOut * 0.78;
  }
  titleOverlay.style.opacity = titleAlpha.toFixed(4);
  titleOverlay.style.transform = `translateY(${((1 - clamp((t - 40.8) / 1.8, 0, 1)) * 10).toFixed(2)}px)`;

  updateLyrics(t, aud);

  composer.render();
}

window.renderFrame = function (frameIdx) {
  updateSceneAtFrame(frameIdx);
  return true;
};

window.totalFrames = analysis.n_frames;
window.sceneReady = true;

updateSceneAtFrame(0);
