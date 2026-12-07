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

// Alight Motion style cubic-bezier approximations
function easeOutQuart(t) {
  t = clamp(t, 0, 1);
  return 1 - Math.pow(1 - t, 4);
}

function easeInCubic(t) {
  t = clamp(t, 0, 1);
  return t * t * t;
}

// Smooth time-indexed Catmull-Rom interpolation for cinematic drone camera path
function evalTimedSpline(keyframes, t) {
  if (t <= keyframes[0].t) return keyframes[0].v.clone();
  const last = keyframes[keyframes.length - 1];
  if (t >= last.t) return last.v.clone();

  let i = 0;
  while (i < keyframes.length - 2 && t > keyframes[i + 1].t) i++;

  const k0 = keyframes[Math.max(0, i - 1)];
  const k1 = keyframes[i];
  const k2 = keyframes[i + 1];
  const k3 = keyframes[Math.min(keyframes.length - 1, i + 2)];

  const dt = Math.max(1e-5, k2.t - k1.t);
  const u = clamp((t - k1.t) / dt, 0, 1);
  const u2 = u * u;
  const u3 = u2 * u;

  // Catmull-Rom with centripetal-like 0.5 tension
  const res = new THREE.Vector3();
  for (const ax of ['x', 'y', 'z']) {
    const p0 = k0.v[ax];
    const p1 = k1.v[ax];
    const p2 = k2.v[ax];
    const p3 = k3.v[ax];
    res[ax] =
      0.5 *
      (2 * p1 +
        (-p0 + p2) * u +
        (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 +
        (-p0 + 3 * p1 - 3 * p2 + p3) * u3);
  }
  return res;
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
scene.background = new THREE.Color(0x02040e);
scene.fog = new THREE.FogExp2(0x060716, 0.0068);

const camera = new THREE.PerspectiveCamera(44, WIDTH / HEIGHT, 0.1, 360);

// --- 1. Cosmic Twilight Sky + Violet/Indigo Galaxy Nebula + Misty Horizon ---
const skyGeo = new THREE.PlaneGeometry(460, 350, 1, 1);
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
      for (int i = 0; i < 5; i++) {
        v += amp * noise(p);
        p *= 2.04;
        amp *= 0.5;
      }
      return v;
    }

    void main() {
      vec2 uv = vUv;

      // Deep midnight cosmic palette -> dusty violet/indigo -> soft rose horizon -> deep void
      vec3 zenith = vec3(0.007, 0.011, 0.042);
      vec3 twilightBlue = mix(vec3(0.028, 0.040, 0.122), vec3(0.045, 0.038, 0.135), uPhaseShift);
      vec3 mutedLavender = mix(vec3(0.135, 0.115, 0.275), vec3(0.205, 0.135, 0.295), uPhaseShift);
      vec3 horizonRose = mix(vec3(0.42, 0.23, 0.36), vec3(0.64, 0.32, 0.46), uWarmth);
      vec3 warmMist = vec3(0.80, 0.49, 0.60);
      vec3 abyss = vec3(0.010, 0.012, 0.038);

      float hY = 0.504;
      float dy = uv.y - hY;

      vec3 col = mix(twilightBlue, zenith, smoothstep(0.018, 0.26, dy));
      float lavBand = exp(-pow((dy - 0.025) / 0.068, 2.0));
      col = mix(col, mutedLavender, lavBand * 0.70);

      // Subtle diagonal violet/indigo galaxy nebula band across the sky & deep void
      vec2 galCoord = vec2((uv.x - 0.48) * 1.4, (uv.y - 0.58) * 1.6);
      float angle = 0.42;
      vec2 rGal = vec2(
        galCoord.x * cos(angle) - galCoord.y * sin(angle),
        galCoord.x * sin(angle) + galCoord.y * cos(angle)
      );
      float galBand = exp(-pow(rGal.y / 0.14, 2.0));
      float galNeb = fbm(rGal * 4.2 + vec2(uTime * 0.004, 1.3));
      float galDetail = fbm(rGal * 9.5 - vec2(uTime * 0.006, 2.9));
      float galMask = galBand * smoothstep(-0.35, 0.25, uv.y - 0.32);
      col += vec3(0.18, 0.12, 0.34) * galNeb * galMask * 0.48;
      col += vec3(0.42, 0.22, 0.44) * pow(galDetail, 1.6) * galMask * 0.26;

      // Soft horizon glow behind the gap
      float cx = (uv.x - 0.5) * 1.35;
      float coreBand = exp(-pow(dy / 0.017, 2.0)) * exp(-cx * cx * 1.15);
      float wideGlow = exp(-pow(dy / 0.055, 2.0)) * 0.34;
      float audioMod = 1.0 + uAudioGlow * 0.20;

      col += horizonRose * wideGlow * audioMod;
      col += warmMist * coreBand * (0.30 + uWarmth * 0.16) * audioMod;

      // Silky slow-drifting nocturnal mist
      float mist1 = fbm(vec2(uv.x * 4.2 + uTime * 0.012, uv.y * 7.5 - uTime * 0.005));
      float mist2 = fbm(vec2(uv.x * 7.0 - uTime * 0.015, uv.y * 11.0 + 2.7));
      float mistMask = exp(-pow(dy / 0.088, 2.0));
      col += vec3(0.17, 0.13, 0.31) * mist1 * mistMask * 0.32;
      col += vec3(0.40, 0.22, 0.36) * mist2 * mistMask * (0.12 + uWarmth * 0.09);

      // Deep quiet cosmic void below the cliffs with faint violet galaxy whisper
      vec3 voidCol = abyss + vec3(0.035, 0.022, 0.075) * galNeb * 0.55;
      col = mix(col, voidCol, smoothstep(-0.008, -0.080, dy));

      gl_FragColor = vec4(col, 1.0);
    }
  `,
});
const skyMesh = new THREE.Mesh(skyGeo, skyMat);
skyMesh.position.set(0, 1.0, -115);
scene.add(skyMesh);

// --- 2. Multi-Depth Parallax Mist Layers (Background, Gap, Foreground) ---
const fogPlanes = [];
const fogPlaneProto = new THREE.ShaderMaterial({
  transparent: true,
  depthWrite: false,
  blending: THREE.AdditiveBlending,
  uniforms: {
    uTime: { value: 0 },
    uColorA: { value: new THREE.Color(0x3a2e68) },
    uColorB: { value: new THREE.Color(0x9e5478) },
    uAlpha: { value: 0.05 },
    uSpeed: { value: 0.03 },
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
    uniform float uSpeed;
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
      float n = noise(vec2(vUv.x * 3.8 + uTime * uSpeed + uSeed, vUv.y * 2.8));
      float n2 = noise(vec2(vUv.x * 6.5 - uTime * (uSpeed * 0.7), vUv.y * 4.5 + uSeed));
      vec2 c = (vUv - 0.5) * 2.0;
      float radial = smoothstep(1.0, 0.15, length(c));
      float d = (n * 0.6 + n2 * 0.4) * radial * radial;
      vec3 col = mix(uColorA, uColorB, smoothstep(0.3, 0.8, n2));
      gl_FragColor = vec4(col, d * uAlpha);
    }
  `,
});

for (const cfg of [
  { z: -52, y: -1.8, w: 165, h: 22, alpha: 0.070, speed: 0.018, seed: 1.4, colA: 0x3b2c6b, colB: 0x995276 },
  { z: -26, y: -4.2, w: 120, h: 16, alpha: 0.055, speed: 0.028, seed: 5.2, colA: 0x32285c, colB: 0x86486e },
  { z: -9,  y: -6.2, w: 92,  h: 14, alpha: 0.042, speed: 0.040, seed: 9.1, colA: 0x2b2454, colB: 0x734268 },
  // Subtle foreground parallax mist drifting faster past the camera during orbit & zoom-out
  { z: 4.0, y: -1.2, w: 38,  h: 7.5, alpha: 0.038, speed: 0.065, seed: 13.7, colA: 0x4c3a78, colB: 0xb06b8e },
]) {
  const mat = fogPlaneProto.clone();
  mat.uniforms.uAlpha.value = cfg.alpha;
  mat.uniforms.uSpeed.value = cfg.speed;
  mat.uniforms.uSeed.value = cfg.seed;
  mat.uniforms.uColorA.value = new THREE.Color(cfg.colA);
  mat.uniforms.uColorB.value = new THREE.Color(cfg.colB);
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(cfg.w, cfg.h), mat);
  mesh.position.set(0, cfg.y, cfg.z);
  scene.add(mesh);
  fogPlanes.push(mesh);
}

// --- 3. Solid Black Shadow Cliff Platforms ---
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

// --- 4. Solid Black Shadow Silhouettes: Seated Girl (Left) & Standing Guy (Right) ---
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

// --- 5. Subtle Cosmic Stars & Faint Galaxy Dust ---
function createCosmicAtmosphere() {
  const rng = mulberry32(4242);

  // Twinkling pinpoints in upper sky + faint deep-void cosmic stars
  const starCount = 540;
  const starPos = new Float32Array(starCount * 3);
  const starSeed = new Float32Array(starCount * 2);
  const starCol = new Float32Array(starCount * 3);

  const starPal = [
    new THREE.Color(0xeef2ff), // ice white
    new THREE.Color(0xd2c8ff), // pale lavender
    new THREE.Color(0xffd4e4), // soft rose star
    new THREE.Color(0xc4dcff), // cool blue star
  ];

  for (let i = 0; i < starCount; i++) {
    const isVoidStar = i >= 410;
    starPos[i * 3 + 0] = (rng() - 0.5) * 230.0;
    starPos[i * 3 + 1] = isVoidStar ? -42.0 + rng() * 38.0 : 2.5 + rng() * 88.0;
    starPos[i * 3 + 2] = -98.0 - rng() * 14.0;
    starSeed[i * 2 + 0] = rng() * 6.283;
    starSeed[i * 2 + 1] = isVoidStar ? 0.6 + rng() * 0.6 : 0.8 + rng() * 1.3;

    const c = starPal[Math.floor(rng() * starPal.length)];
    starCol[i * 3 + 0] = c.r;
    starCol[i * 3 + 1] = c.g;
    starCol[i * 3 + 2] = c.b;
  }

  const sGeo = new THREE.BufferGeometry();
  sGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
  sGeo.setAttribute('aSeed', new THREE.BufferAttribute(starSeed, 2));
  sGeo.setAttribute('aColor', new THREE.BufferAttribute(starCol, 3));

  const sMat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    uniforms: { uTime: { value: 0 } },
    vertexShader: `
      attribute vec2 aSeed;
      attribute vec3 aColor;
      varying float vTwinkle;
      varying vec3 vColor;
      uniform float uTime;
      void main() {
        vColor = aColor;
        vTwinkle = 0.30 + 0.70 * pow(0.5 + 0.5 * sin(uTime * 1.3 + aSeed.x), 1.6);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = 2.0 * aSeed.y;
      }
    `,
    fragmentShader: `
      varying float vTwinkle;
      varying vec3 vColor;
      void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        if (d > 1.0) discard;
        float a = exp(-d * d * 4.2) * vTwinkle * 0.78;
        gl_FragColor = vec4(vColor, a);
      }
    `,
  });
  scene.add(new THREE.Points(sGeo, sMat));

  // Very sparse cosmic galaxy dust motes (75 total, subtle depth)
  const count = 75;
  const positions = new Float32Array(count * 3);
  const seeds = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    const nearGirl = i < 22;
    positions[i * 3 + 0] = nearGirl ? -12.2 + rng() * 6.0 : (rng() - 0.5) * 28.0;
    positions[i * 3 + 1] = nearGirl ? -0.6 + rng() * 4.2 : -6.0 + rng() * 14.0;
    positions[i * 3 + 2] = nearGirl ? -2.2 + rng() * 4.8 : -34.0 + rng() * 48.0;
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
        pos.x = mod(pos.x + uTime * 0.14 * spd + 14.0, 28.0) - 14.0;
        pos.y += sin(uTime * 0.42 * spd + ph) * 0.22;
        vec4 mv = modelViewMatrix * vec4(pos, 1.0);
        gl_Position = projectionMatrix * mv;
        float dist = max(1.0, -mv.z);
        gl_PointSize = clamp((15.0 * spd) / dist, 1.2, 6.5);
        vAlpha = (0.14 + 0.12 * sin(uTime * 0.9 + ph)) * smoothstep(85.0, 14.0, dist);
      }
    `,
    fragmentShader: `
      varying float vAlpha;
      void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        if (d > 1.0) discard;
        gl_FragColor = vec4(0.92, 0.80, 0.94, exp(-d * d * 4.6) * vAlpha);
      }
    `,
  });
  scene.add(new THREE.Points(pGeo, pMat));

  return { sMat, pMat };
}
const atmosphere = createCosmicAtmosphere();

// --- 6. Razor-Thin Delicate Red String Across the Gap ---
function createRedString() {
  const segs = 220;
  const positions = new Float32Array((segs + 1) * 2 * 3);
  const uvs = new Float32Array((segs + 1) * 2 * 2);
  const indices = [];

  for (let i = 0; i <= segs; i++) {
    const u = i / segs;
    const x = THREE.MathUtils.lerp(-8.92, 8.92, u);
    const yBase = THREE.MathUtils.lerp(0.46, 0.96, u) - 0.72 * Math.sin(u * Math.PI);
    const z = 0.16;

    // Two vertices per cross-section (ribbon stretched vertically in Y)
    for (let side = 0; side < 2; side++) {
      const idx = (i * 2 + side) * 3;
      positions[idx + 0] = x;
      positions[idx + 1] = yBase;
      positions[idx + 2] = z;

      const uvIdx = (i * 2 + side) * 2;
      uvs[uvIdx + 0] = u;
      uvs[uvIdx + 1] = side;
    }

    if (i < segs) {
      const a = i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, b, c, b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);

  const mat = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.NormalBlending,
    uniforms: {
      uTime: { value: 0 },
      uBaseAlpha: { value: 0.45 },
      uSparkPos: { value: -0.2 },
      uSparkStrength: { value: 0.0 },
      uHalfWidth: { value: 0.044 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      uniform float uTime;
      uniform float uHalfWidth;

      void main() {
        vUv = uv;
        vec3 pos = position;

        // Subtle pinned wind sway along the gap
        float pin = sin(uv.x * 3.14159265);
        float swayY = pin * (0.075 * sin(uTime * 1.15 + uv.x * 5.2) + 0.032 * cos(uTime * 2.1 - uv.x * 9.0));
        float swayZ = pin * 0.045 * sin(uTime * 0.85 + uv.x * 3.8);

        pos.y += swayY + (uv.y - 0.5) * 2.0 * uHalfWidth;
        pos.z += swayZ;

        gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec2 vUv;
      uniform float uBaseAlpha;
      uniform float uSparkPos;
      uniform float uSparkStrength;

      void main() {
        float vDist = abs(vUv.y - 0.5) * 2.0;
        // Razor-thin crimson core + delicate ruby edge
        float core = exp(-vDist * vDist * 18.0);
        float halo = exp(-vDist * vDist * 4.5) * 0.30;

        // Traveling warm spark/pulse along the red string
        float dSpark = abs(vUv.x - uSparkPos);
        float spark = exp(-dSpark * dSpark * 260.0) * uSparkStrength;
        float sparkTail = exp(-max(0.0, uSparkPos - vUv.x) * 18.0) * step(vUv.x, uSparkPos) * uSparkStrength * 0.45;

        float endFade = smoothstep(0.0, 0.03, vUv.x) * smoothstep(1.0, 0.97, vUv.x);

        vec3 crimson = vec3(0.78, 0.06, 0.14);
        vec3 warmSpark = vec3(1.0, 0.48, 0.42);
        vec3 col = mix(crimson, warmSpark, clamp((spark + sparkTail) * 1.15, 0.0, 1.0));

        float alpha = clamp(((core * 1.25 + halo) * uBaseAlpha + (core + halo) * (spark + sparkTail) * 0.85) * endFade, 0.0, 0.95);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });

  const mesh = new THREE.Mesh(geo, mat);
  scene.add(mesh);
  return mat;
}
const redStringMat = createRedString();

// --- 7. Post-Processing: Filmic Bloom, Warm Halation, 35mm Grain, Vignette & Fade ---
const renderTarget = new THREE.WebGLRenderTarget(WIDTH, HEIGHT, {
  type: THREE.HalfFloatType,
  samples: 4,
});
const composer = new EffectComposer(renderer, renderTarget);
composer.addPass(new RenderPass(scene, camera));

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(WIDTH, HEIGHT),
  0.30,
  0.52,
  0.70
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

// Exact vocal-synced lyric cues with Alight Motion mixed-font styling
const LYRIC_CUES = [
  {
    start: 0.35,
    end: 8.40,
    inDur: 0.85,
    outDur: 0.75,
    main: 'I know a place...',
    accent: '',
    mainClass: '',
    inSlideY: 18,
  },
  {
    start: 9.80,
    end: 18.80,
    inDur: 0.80,
    outDur: 0.85,
    main: 'It\u2019s somewhere I go when I need to',
    accent: 'remember your face',
    accentStart: 14.3,
    accentDur: 0.70,
    mainClass: '',
    accentClass: '',
    inSlideY: 16,
  },
  {
    start: 20.15,
    end: 26.20,
    inDur: 0.65,
    outDur: 0.60,
    main: 'And there was something \u2019bout you',
    accent: 'that now I can\u2019t remember',
    accentStart: 22.8,
    accentDur: 0.60,
    mainClass: '',
    accentClass: '',
    inSlideY: 14,
  },
  {
    start: 26.40,
    end: 31.65,
    inDur: 0.55,
    outDur: 0.55,
    main: 'It\u2019s the same damn thing',
    accent: 'that made my heart surrender',
    accentStart: 28.7,
    accentDur: 0.55,
    mainClass: '',
    accentClass: '',
    inSlideY: 14,
  },
  {
    start: 31.85,
    end: 34.45,
    inDur: 0.42,
    outDur: 0.38,
    main: 'And I miss you on a train',
    accent: '',
    mainClass: 'sans-whisper',
    inSlideY: 12,
  },
  {
    start: 34.55,
    end: 37.05,
    inDur: 0.42,
    outDur: 0.38,
    main: 'I miss you in the morning',
    accent: '',
    mainClass: 'sans-whisper',
    inSlideY: 12,
  },
  {
    start: 37.15,
    end: 40.55,
    inDur: 0.45,
    outDur: 0.45,
    main: 'I never know what to think about',
    accent: '',
    mainClass: '',
    inSlideY: 14,
  },
  {
    start: 40.70,
    end: 45.25,
    inDur: 0.55,
    outDur: 0.50,
    main: 'I think about you',
    accent: 'don\u2019t let go',
    accentStart: 43.9,
    accentDur: 0.48,
    mainClass: '',
    accentClass: 'sans-echo',
    inSlideY: 16,
  },
  {
    start: 45.40,
    end: 50.45,
    inDur: 0.55,
    outDur: 0.50,
    main: 'About you',
    accent: 'don\u2019t let go',
    accentStart: 48.8,
    accentDur: 0.48,
    mainClass: '',
    accentClass: 'sans-echo',
    inSlideY: 16,
  },
  {
    start: 50.65,
    end: 58.65,
    inDur: 0.60,
    outDur: 1.15,
    main: 'Do you think I have forgotten',
    accent: 'about you?',
    accentStart: 55.25,
    accentDur: 0.65,
    mainClass: '',
    accentClass: '',
    inSlideY: 18,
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
    lyricOverlay.style.filter = 'blur(0px)';
    return;
  }

  // Stage 1: IN (easeOutQuart slide + scale-settle + unblur)
  const inRaw = clamp((t - active.start) / active.inDur, 0, 1);
  const inEased = easeOutQuart(inRaw);

  // Stage 3: OUT (easeInCubic float-out + slight expansion + blur-out)
  const outStart = active.end - active.outDur;
  const outRaw = clamp((t - outStart) / active.outDur, 0, 1);
  const outEased = easeInCubic(outRaw);

  // Stage 2: IN-BETWEEN continuous organic float & tracking expansion
  const dur = Math.max(0.1, active.end - active.start);
  const life = clamp((t - active.start) / dur, 0, 1);
  const floatY = Math.sin(t * 1.55 + active.start) * 2.5 - life * 3.5;

  const yOffset = (1.0 - inEased) * (active.inSlideY || 14) + floatY - outEased * 14.0;
  const scale = (0.93 + 0.07 * inEased) * (1.0 + outEased * 0.032 + aud.kickImp * 0.011);
  const blurPx = (1.0 - inEased) * 7.5 + outEased * 7.0;
  const alpha = clamp(inEased * (1.0 - outEased), 0, 1);

  lyricMain.className = active.mainClass || '';
  lyricMain.textContent = active.main;
  const baseTrack = active.mainClass === 'sans-whisper' ? 0.14 : 0.035;
  lyricMain.style.letterSpacing = `${(baseTrack + life * 0.028).toFixed(4)}em`;

  lyricOverlay.style.opacity = (alpha * 0.95).toFixed(4);
  lyricOverlay.style.transform = `translateY(${yOffset.toFixed(2)}px) scale(${scale.toFixed(4)})`;
  lyricOverlay.style.filter = blurPx > 0.08 ? `blur(${blurPx.toFixed(2)}px)` : 'none';

  const glowBlur = 16 + aud.mid * 10 + aud.kickImp * 8;
  const glowAlpha = 0.45 + aud.mid * 0.20;
  lyricOverlay.style.textShadow =
    `0 0 ${glowBlur.toFixed(1)}px rgba(255, 236, 246, ${glowAlpha.toFixed(2)}), ` +
    `0 0 ${(glowBlur * 2.1).toFixed(1)}px rgba(212, 134, 182, ${(glowAlpha * 0.78).toFixed(2)}), ` +
    `0 2px 14px rgba(4, 5, 16, 0.9)`;

  if (active.accent) {
    lyricAccent.className = active.accentClass || '';
    lyricAccent.textContent = active.accent;
    const accRaw = clamp((t - active.accentStart) / active.accentDur, 0, 1);
    const accIn = easeOutQuart(accRaw);
    const accBlur = (1.0 - accIn) * 6.5;
    const accScale = 0.94 + 0.06 * accIn;
    lyricAccent.style.opacity = accIn.toFixed(4);
    lyricAccent.style.transform = `translateY(${((1.0 - accIn) * 10.0).toFixed(2)}px) scale(${accScale.toFixed(4)})`;
    lyricAccent.style.filter = accBlur > 0.08 ? `blur(${accBlur.toFixed(2)}px)` : 'none';
  } else {
    lyricAccent.textContent = '';
    lyricAccent.style.opacity = '0';
  }
}

// --- 8. Drone-Style Orbit -> Parallax Pull-Back -> Wide Reveal Spline ---
const CAM_POS_KEYS = [
  { t: 0.0,  v: new THREE.Vector3(-11.45, 1.44, 4.95) }, // Angled behind her shoulder/hair
  { t: 4.0,  v: new THREE.Vector3(-10.15, 1.66, 6.45) }, // Sweeping drone orbit around her side
  { t: 8.0,  v: new THREE.Vector3(-7.75,  1.84, 9.65) }, // Arcs past her front-right opening the void
  { t: 13.0, v: new THREE.Vector3(-5.90,  1.92, 15.2) }, // Seamless transition into pull-back
  { t: 24.0, v: new THREE.Vector3(-3.80,  2.05, 25.8) }, // Wide mid-gap parallax pull
  { t: 34.0, v: new THREE.Vector3(-2.75,  2.15, 34.2) }, // Quiet vast gap
  { t: 45.0, v: new THREE.Vector3(-1.85,  2.24, 43.8) }, // Opposite cliff still veiled until ~48s
  { t: 53.5, v: new THREE.Vector3(0.0,    2.30, 54.4) }, // Wide symmetrical reveal locks in
  { t: 60.0, v: new THREE.Vector3(0.0,    2.32, 56.2) }, // Serene final hold
];

const CAM_LOOK_KEYS = [
  { t: 0.0,  v: new THREE.Vector3(-8.92, 0.72, 0.15) },
  { t: 4.0,  v: new THREE.Vector3(-8.86, 0.68, 0.12) },
  { t: 8.0,  v: new THREE.Vector3(-8.40, 0.58, 0.05) },
  { t: 13.0, v: new THREE.Vector3(-5.70, 0.44, 0.00) },
  { t: 24.0, v: new THREE.Vector3(-3.40, 0.30, 0.00) },
  { t: 34.0, v: new THREE.Vector3(-2.40, 0.22, 0.00) },
  { t: 45.0, v: new THREE.Vector3(-1.60, 0.18, 0.00) },
  { t: 53.5, v: new THREE.Vector3(0.00,  0.15, 0.00) },
  { t: 60.0, v: new THREE.Vector3(0.00,  0.15, 0.00) },
];

function updateSceneAtFrame(frameIdx) {
  const t = frameIdx / analysis.fps;
  const aud = sampleAudio(t);

  const camPos = evalTimedSpline(CAM_POS_KEYS, t);
  const lookAt = evalTimedSpline(CAM_LOOK_KEYS, t);
  camera.position.copy(camPos);
  camera.lookAt(lookAt);

  // Subtle silhouette wind animation
  girl.torsoGroup.rotation.z = -0.12 + Math.sin(t * 1.2) * 0.014;
  for (const s of girl.hairStrands) {
    const wave = Math.sin(t * 2.6 + s.phase) * (0.055 + aud.mid * 0.04);
    s.root.rotation.z = s.baseRotZ + wave;
    s.tip.rotation.z = -0.14 + Math.sin(t * 3.6 + s.phase - 0.8) * 0.065;
  }
  guy.coatTail.rotation.z = 0.14 + Math.sin(t * 2.2) * 0.045;

  // Cosmic sky & multi-depth mist updates
  skyMat.uniforms.uTime.value = t;
  skyMat.uniforms.uPhaseShift.value = smoothstep(10.0, 48.0, t);
  skyMat.uniforms.uWarmth.value = smoothstep(20.0, 54.0, t);
  skyMat.uniforms.uAudioGlow.value = aud.rms * 0.65 + aud.kickImp * 0.35;

  for (const fp of fogPlanes) {
    fp.material.uniforms.uTime.value = t;
  }
  atmosphere.sMat.uniforms.uTime.value = t;
  atmosphere.pMat.uniforms.uTime.value = t;

  // Delicate red string: whisper-faint early -> clear deep crimson thread + traveling spark later
  redStringMat.uniforms.uTime.value = t;
  const baseStr = 0.24 + 0.44 * smoothstep(10.0, 48.0, t) + aud.mid * 0.08;
  redStringMat.uniforms.uBaseAlpha.value = baseStr;

  // Scale world ribbon half-width gently with camera distance so it stays razor-thin at all zoom levels
  const distFactor = clamp(camPos.z / 54.0, 0.22, 1.05);
  redStringMat.uniforms.uHalfWidth.value = 0.042 * (0.38 + 0.62 * distFactor);

  // Traveling spark glides smoothly across the gap toward the final refrain (22s -> 59s)
  let sparkPos = -0.25;
  let sparkStr = 0.0;
  if (t >= 22.0) {
    const cycle = ((t - 22.0) % 5.2) / 5.2;
    sparkPos = -0.05 + cycle * 1.12;
    sparkStr = (0.28 + 0.58 * smoothstep(24.0, 52.0, t)) * (1.0 + aud.kickImp * 0.35);
  }
  redStringMat.uniforms.uSparkPos.value = sparkPos;
  redStringMat.uniforms.uSparkStrength.value = sparkStr;

  bloomPass.strength = 0.28 + aud.mid * 0.10 + aud.kickImp * 0.06;
  postPass.uniforms.uFrame.value = frameIdx;

  // Clean fade-in (0.0-0.6s) and fade-out (58.1-60.0s)
  const fadeIn = smoothstep(0.0, 0.6, t);
  const fadeOut = 1.0 - smoothstep(58.1, 60.0, t);
  postPass.uniforms.uFade.value = fadeIn * fadeOut;

  // Alight Motion style title card during final refrain (40.8s - 58.6s)
  if (t >= 40.8 && t < 58.6) {
    const tIn = easeOutQuart(clamp((t - 40.8) / 1.4, 0, 1));
    const tOut = easeInCubic(clamp((t - 57.0) / 1.6, 0, 1));
    const titleAlpha = tIn * (1.0 - tOut) * 0.80;
    const titleBlur = (1.0 - tIn) * 6.0 + tOut * 6.0;
    const titleY = (1.0 - tIn) * 14.0 - tOut * 10.0;
    titleOverlay.style.opacity = titleAlpha.toFixed(4);
    titleOverlay.style.transform = `translateY(${titleY.toFixed(2)}px) scale(${(0.95 + 0.05 * tIn).toFixed(4)})`;
    titleOverlay.style.filter = titleBlur > 0.08 ? `blur(${titleBlur.toFixed(2)}px)` : 'none';
  } else {
    titleOverlay.style.opacity = '0';
  }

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
