import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const params = {
  shape: 'speed_bump',
  speed: 8.0,
  height: 0.12,
  width: 1.1,
  spacing: 5.0,
  springK: 28000,
  damperC: 3200,
  tireK: 180000,
  sprungMass: 250,
  unsprungMass: 35,
  paused: false,
};

const sim = {
  distance: 0,
  zS: 0,
  vS: 0,
  zU: 0,
  vU: 0,
};

function sampleRoad(x) {
  if (params.shape === 'sine_wave') {
    return params.height * 0.5 * (1 + Math.sin((2 * Math.PI * x) / params.spacing));
  }
  if (params.shape === 'washboard') {
    return params.height * 0.5 * Math.sin((2 * Math.PI * x) / Math.max(0.35, params.width));
  }
  const phase = ((x % params.spacing) + params.spacing) % params.spacing;
  const halfW = params.width * 0.5;
  const dist = Math.abs(phase - params.spacing * 0.5);
  if (params.shape === 'speed_bump') {
    return dist >= halfW ? 0 : params.height * Math.pow(Math.cos((dist / halfW) * (Math.PI * 0.5)), 2);
  }
  if (params.shape === 'pothole') {
    return dist >= halfW ? 0 : -params.height * Math.pow(Math.cos((dist / halfW) * (Math.PI * 0.5)), 2);
  }
  return dist < halfW ? params.height : 0;
}

// Three.js scene
const root = document.getElementById('canvas-root');
const scene = new THREE.Scene();
scene.background = new THREE.Color('#0b0f17');
scene.fog = new THREE.Fog('#0b0f17', 12, 34);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 100);
camera.position.set(2.8, 1.9, 3.6);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
root.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0.65, 0);

// Lights
scene.add(new THREE.HemisphereLight('#cbd5e1', '#1e293b', 0.9));
const dirLight = new THREE.DirectionalLight('#f8fafc', 1.6);
dirLight.position.set(5, 8, 4);
dirLight.castShadow = true;
scene.add(dirLight);

// Treadmill road mesh
const roadSegX = 160;
const roadLen = 20;
const roadWidth = 3.2;
const roadGeo = new THREE.PlaneGeometry(roadLen, roadWidth, roadSegX, 1);
roadGeo.rotateX(-Math.PI / 2);
const roadMat = new THREE.MeshStandardMaterial({
  color: '#1e293b',
  roughness: 0.85,
  metalness: 0.08,
  flatShading: false,
});
const roadMesh = new THREE.Mesh(roadGeo, roadMat);
roadMesh.receiveShadow = true;
scene.add(roadMesh);

// Side curbs / treadmill frame
const railGeo = new THREE.BoxGeometry(roadLen, 0.16, 0.18);
const railMat = new THREE.MeshStandardMaterial({ color: '#334155', metalness: 0.4, roughness: 0.5 });
const leftRail = new THREE.Mesh(railGeo, railMat);
leftRail.position.set(0, -0.05, -roadWidth / 2 - 0.1);
const rightRail = leftRail.clone();
rightRail.position.z = roadWidth / 2 + 0.1;
scene.add(leftRail, rightRail);

// Wheel assembly
const wheelRadius = 0.32;
const wheelGroup = new THREE.Group();
const tire = new THREE.Mesh(
  new THREE.CylinderGeometry(wheelRadius, wheelRadius, 0.24, 32),
  new THREE.MeshStandardMaterial({ color: '#0f172a', roughness: 0.9 }),
);
tire.rotation.x = Math.PI / 2;
tire.castShadow = true;
wheelGroup.add(tire);

const rim = new THREE.Mesh(
  new THREE.CylinderGeometry(0.2, 0.2, 0.25, 16),
  new THREE.MeshStandardMaterial({ color: '#38bdf8', metalness: 0.7, roughness: 0.25 }),
);
rim.rotation.x = Math.PI / 2;
wheelGroup.add(rim);

// Spoke bar so rotation is visibly obvious
const spoke = new THREE.Mesh(
  new THREE.BoxGeometry(0.36, 0.04, 0.26),
  new THREE.MeshStandardMaterial({ color: '#e2e8f0' }),
);
wheelGroup.add(spoke);
scene.add(wheelGroup);

// Upright hub
const upright = new THREE.Mesh(
  new THREE.BoxGeometry(0.14, 0.34, 0.12),
  new THREE.MeshStandardMaterial({ color: '#64748b', metalness: 0.6, roughness: 0.3 }),
);
scene.add(upright);

// Chassis corner block
const chassis = new THREE.Mesh(
  new THREE.BoxGeometry(0.9, 0.32, 0.7),
  new THREE.MeshStandardMaterial({ color: '#e2e8f0', metalness: 0.3, roughness: 0.35 }),
);
chassis.castShadow = true;
chassis.position.set(0, 0.95, -0.58);
scene.add(chassis);

// Control arms & pushrod helper
function makeLink(color, radius = 0.022) {
  const geo = new THREE.CylinderGeometry(radius, radius, 1, 10);
  const mat = new THREE.MeshStandardMaterial({ color, metalness: 0.6, roughness: 0.3 });
  const mesh = new THREE.Mesh(geo, mat);
  scene.add(mesh);
  return mesh;
}

const upperArm = makeLink('#38bdf8', 0.02);
const lowerArm = makeLink('#22d3ee', 0.022);
const pushrod = makeLink('#f59e0b', 0.018);
const coilover = makeLink('#f43f5e', 0.036);

function alignLink(mesh, a, b) {
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = dir.length();
  mesh.scale.set(1, Math.max(0.01, len), 1);
  mesh.position.copy(a).addScaledVector(dir, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
}

// Bind controls
function bindRange(id, labelId, fmt, key) {
  const input = document.getElementById(id);
  const label = document.getElementById(labelId);
  const update = () => {
    params[key] = Number(input.value);
    label.textContent = fmt(params[key]);
  };
  input.addEventListener('input', update);
  update();
}

document.getElementById('shape').addEventListener('change', (e) => {
  params.shape = e.target.value;
});
bindRange('speed', 'speed-val', (v) => `${v.toFixed(1)} m/s`, 'speed');
bindRange('height', 'height-val', (v) => `${v.toFixed(2)} m`, 'height');
bindRange('width', 'width-val', (v) => `${v.toFixed(2)} m`, 'width');
bindRange('spacing', 'spacing-val', (v) => `${v.toFixed(1)} m`, 'spacing');
bindRange('spring', 'spring-val', (v) => `${(v / 1000).toFixed(0)} kN/m`, 'springK');
bindRange('damper', 'damper-val', (v) => `${v.toFixed(0)} N·s/m`, 'damperC');

const toggleBtn = document.getElementById('toggle');
toggleBtn.addEventListener('click', () => {
  params.paused = !params.paused;
  toggleBtn.textContent = params.paused ? 'Resume' : 'Pause';
});
document.getElementById('reset').addEventListener('click', () => {
  sim.distance = 0;
  sim.zS = 0;
  sim.vS = 0;
  sim.zU = 0;
  sim.vU = 0;
});

const stRoad = document.getElementById('st-road');
const stWheel = document.getElementById('st-wheel');
const stChassis = document.getElementById('st-chassis');
const stTire = document.getElementById('st-tire');
const stSusp = document.getElementById('st-susp');

let lastTime = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.03, (now - lastTime) / 1000);
  lastTime = now;

  let roadZ = sampleRoad(sim.distance);
  let fTire = 0;
  let fSusp = 0;

  if (!params.paused) {
    const subSteps = 6;
    const h = dt / subSteps;
    for (let i = 0; i < subSteps; i += 1) {
      sim.distance += params.speed * h;
      roadZ = sampleRoad(sim.distance);
      fSusp = -params.springK * (sim.zS - sim.zU) - params.damperC * (sim.vS - sim.vU);
      fTire = params.tireK * (roadZ - sim.zU);
      const aS = fSusp / params.sprungMass;
      const aU = (fTire - fSusp) / params.unsprungMass;
      sim.vS += aS * h;
      sim.zS += sim.vS * h;
      sim.vU += aU * h;
      sim.zU += sim.vU * h;
    }
    wheelGroup.rotation.z -= (params.speed * dt) / wheelRadius;
  }

  // Deform treadmill road vertices
  const pos = roadGeo.attributes.position;
  for (let i = 0; i < pos.count; i += 1) {
    const x = pos.getX(i);
    pos.setY(i, sampleRoad(sim.distance + x));
  }
  pos.needsUpdate = true;
  roadGeo.computeVertexNormals();

  // Position wheel, upright, chassis
  const wheelY = wheelRadius + sim.zU;
  wheelGroup.position.set(0, wheelY, 0);
  upright.position.set(0, wheelY, -0.18);
  chassis.position.set(0, 0.92 + sim.zS, -0.68);

  // Align wishbones, pushrod, coilover
  alignLink(upperArm, new THREE.Vector3(0, wheelY + 0.14, -0.18), new THREE.Vector3(0, chassis.position.y - 0.04, -0.58));
  alignLink(lowerArm, new THREE.Vector3(0, wheelY - 0.12, -0.18), new THREE.Vector3(0, chassis.position.y - 0.18, -0.58));
  alignLink(pushrod, new THREE.Vector3(0, wheelY - 0.08, -0.2), new THREE.Vector3(0, chassis.position.y + 0.08, -0.45));
  alignLink(coilover, new THREE.Vector3(0, wheelY + 0.05, -0.28), new THREE.Vector3(0, chassis.position.y + 0.12, -0.62));

  stRoad.textContent = `${(roadZ * 100).toFixed(2)} cm`;
  stWheel.textContent = `${(sim.zU * 100).toFixed(2)} cm`;
  stChassis.textContent = `${(sim.zS * 100).toFixed(2)} cm`;
  stTire.textContent = `${Math.round(fTire)} N`;
  stSusp.textContent = `${Math.round(fSusp)} N`;

  controls.update();
  renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

requestAnimationFrame(animate);
