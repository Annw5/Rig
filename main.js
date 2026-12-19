import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { FaceLandmarker, PoseLandmarker, HandLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';

// ======================= НАСТРОЙКИ =======================
// Если что-то двигается наоборот, меняй знаки (1 и -1)
const FILTER = { min: 1, beta: 1 };   // min меньше = меньше дрожь, но больше задержка

// Голова
const YAW_SIGN = -1, PITCH_SIGN = 1, ROLL_SIGN = -1;
const MAX_ANGLE = { yaw: 1.0, pitch: 0.8, roll: 0.7 }, MAX_VALID = { yaw: 1.4, pitch: 1.1, roll: 1.0 };
const NECK_SHARE = 0.3, HEAD_SMOOTH = 0.4, LOST_SMOOTH = 0.05, LOST_DELAY = 400;
const GAZE = { yaw: -100, pitch: 80 };   // взгляд. Плохо реагирует: увеличь. Идёт не туда: смени знак

// Положение модели по положению лица
const POS_SIGN = { x: -1, y: 1, z: 1 }, POS_GAIN = { x: 0.012, y: 0.012, z: 0.03 };
const POS_MAX = { x: 0.6, y: 0.4, z: 1.2 }, POS_SMOOTH = 0.15;

// Руки и пальцы
const ARM_SIGN = { x: -1, y: -1, z: -1 };
const ARM_REST_OUT = 0.25, ARM_SMOOTH = 0.3, VISIBLE = 0.5, POSE_EVERY = 2;
const TWIST_SHARE = 0.5;   // доля скручивания кисти, уходящая в предплечье (0 = всё в запястье, 1 = всё в предплечье)
const FINGER_SMOOTH = 0.5, FINGER_MAX = 1.6, FINGER_DEAD = 0.1, SPREAD_MAX = 0.4;
// Большой палец: гнётся не туда: смени знак. rest: изгиб раскрытой ладони по суставам, он вычитается
const THUMB = { y: 1, z: 0.4, rest: [0.6, 0.2, 0.1] };

// Плечи и корпус
const SHOULDER_SIGN = 1, SHOULDER_GAIN = 5, SHOULDER_DEAD = 0.01, SHOULDER_MAX = 0.7, SHOULDER_SMOOTH = 0.3;
const TORSO_PITCH_SIGN = 1, TORSO_PITCH_GAIN = 0.012, TORSO_PITCH_DEAD = 1.5;
const TORSO_ROLL_SIGN = 1, TORSO_YAW_SIGN = -1, TORSO_DEAD = 0.03;
const TORSO_MAX = { pitch: 0.35, yaw: 0.6, roll: 0.4 }, TORSO_SMOOTH = 0.2;

// Лицо
const RANGE = { pucker: 0.5, smile: 0.5, brow: 0.5 };
const DEAD = 0.08, SORROW_GAIN = 1, BLINK_MAX_BASE = 0.25, BLINK_LOOKDOWN = 0.8, JAW_MAX_BASE = 0.03;

// Рот = камера + микрофон
// gate: насколько широко нужно открыть рот перед камерой, чтобы звук вообще мог его двигать (больше = строже, «хмммм» с закрытым ртом не открывает рот)
// trust: при какой громкости форму гласной берём из звука, а не просто «а»
const MOUTH = { up: 0.6, down: 0.3, gate: 4, trust: 3 };
// f1 / f2: полосы поиска формант. *Range: частоты «минимума» и «максимума»
const AUDIO = { f1: [200, 1000], f1Range: [350, 700], f2: [1000, 3000], f2Range: [1300, 2200], floor: 80 };

// Поза «сидя»
const SIT_POSE = {
  hipsHeight: 0.1,             // высота таза над полом, доля от роста таза стоя
  lean: 0.03,                  // наклон корпуса вперёд
  thighPitch: -1.35, thighYaw: 0.85,
  shinYaw: 1.15, shinPitchUnder: 1.35, shinPitchOver: 1.6,
  footYaw: 1.2, footPitch: 0.3,
  fingerCurl: 0.3,
  upperArm: [0.35, -1, 0],     // плечо: вниз и чуть наружу
  lowerArm: [0.3, -0.55, 0.75] // предплечье: вперёд и вниз, кисти на ноутбуке
};
const SIT_SMOOTH = 0.15;
// Ноутбук на коленях. Размеры в длинах бедра модели. up: высота над тазом, forward: вынос вперёд, lean: наклон крышки назад
const LAPTOP = { width: 1.2, depth: 0.75, thick: 0.06, up: 0.22, forward: 0.6, lean: 0.25 };

// Ветер
const WIND = { power: 0.5 };
const SKIRT_Y = 1.15;            // кости ниже этой высоты (доля от высоты таза) считаются юбкой
const SIT_SKIRT_GRAVITY = 1.5;   // сидя юбку прижимает сильнее, а ветер на неё не действует

// Пальцы: название, номер первой точки руки, названия суставов
const P = ['Proximal', 'Intermediate', 'Distal'];
const FINGERS = [['Thumb', 1, ['Metacarpal', 'Proximal', 'Distal']], ['Index', 5, P], ['Middle', 9, P], ['Ring', 13, P], ['Little', 17, P]];

// Эти значения не сохраняются между запусками
const BODY_KEYS = ['headX', 'headY', 'headZ', 'gapLeft', 'gapRight', 'torsoRoll', 'torsoYaw'];

// ======================= ПОМОЩНИКИ =======================
const $ = (id) => document.getElementById(id);
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const limit = (v, max, min = -max) => Math.max(min, Math.min(max, v));
const dead = (v, d) => (Math.abs(v) <= d ? 0 : v - Math.sign(v) * d);
const fmt = (v) => (v === undefined || v === null ? '-' : v.toFixed(2));
const vis = (p) => (p?.visibility ?? 0) > VISIBLE;
const other = (s) => (s === 'Left' ? 'Right' : 'Left');
const onOff = (button, text, on) => { button.textContent = text + ': ' + (on ? 'вкл' : 'выкл'); };

// Шаг к цели: вверх с одной скоростью, вниз с другой
const approach = (cur, target, up = 0.5, down = 0.5) => {
  const t = clamp01(target);
  return cur + (t - cur) * (t > cur ? up : down);
};

// Диапазон, который подстраивается под твоё самое сильное движение
function autoRange(minPeak, decay, deadZone) {
  const r = {
    peak: minPeak,
    level(value) {
      const v = Math.max(0, value);
      r.peak = Math.max(v, r.peak * decay, minPeak);
      return clamp01((v - deadZone) / (r.peak - deadZone));
    }
  };
  return r;
}
const jawRange = autoRange(0.08, 0.99, 0.02);
const voiceRange = autoRange(0.04, 0.998, 0.01);
const blinkRanges = { Left: autoRange(0.25, 0.995, 0.05), Right: autoRange(0.25, 0.995, 0.05) };

// Фильтр One Euro: гасит дрожь в покое, не отставая при быстром движении
function oneEuro() {
  let x, dx = 0, t0;
  const alpha = (cutoff, dt) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
  return (v, t) => {
    if (x === undefined) { x = v; t0 = t; return v; }
    const dt = Math.max(t - t0, 1e-3);
    t0 = t;
    dx += alpha(1, dt) * ((v - x) / dt - dx);
    x += alpha(FILTER.min + FILTER.beta * Math.abs(dx), dt) * (v - x);
    return x;
  };
}
const filters = {};
const smooth = (key, v, t) => (filters[key] ??= oneEuro())(v, t);

// ======================= СЦЕНА =======================
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, innerWidth / innerHeight, 0.1, 20);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(devicePixelRatio);
document.body.appendChild(renderer.domElement);

const sun = new THREE.DirectionalLight(0xffffff, 2);
sun.position.set(1, 1, 1);
scene.add(sun, new THREE.AmbientLight(0xffffff, 0.8));

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

const controls = new OrbitControls(camera, renderer.domElement);
Object.assign(controls, { enabled: false, enableDamping: true, enablePan: false, minDistance: 1.5, maxDistance: 8 });   // включается только в позе «сидя»

const VIEWS = { stand: [[0, 0.85, 4.2], [0, 0.85, 0]], sit: [[1.3, 0.7, 3.4], [0, 0.45, 0]] };
function setView(name) {
  camera.position.set(...VIEWS[name][0]);
  controls.target.set(...VIEWS[name][1]);
  controls.update();
}
setView('stand');

// ======================= ИНТЕРФЕЙС =======================
const [video, cameraButton, calibrateButton, resetButton, bgButton, bodyButton, micButton, sitButton, windButton, debugBox, exprBox, panel] =
  ['video', 'cameraButton', 'calibrateButton', 'resetButton', 'bgButton', 'bodyButton', 'micButton', 'sitButton', 'windButton', 'debug', 'exprBox', 'panel'].map($);

let fist = false, fingerCurl;   // F: тест кулака
addEventListener('keydown', (e) => {
  if (e.code === 'KeyH') panel.hidden = !panel.hidden;
  if (e.code === 'KeyF') fist = !fist;
});

const BGS = {
  dark: ['тёмный', 0x222222, '#222'],
  green: ['зелёный', 0x00ff00, '#00ff00'],
  transparent: ['прозрачный', null, 'transparent']
};
let bgMode = localStorage.getItem('bgMode');
if (!BGS[bgMode]) bgMode = 'dark';

function applyBackground() {
  const [name, color, css] = BGS[bgMode];
  scene.background = color === null ? null : new THREE.Color(color);
  document.body.style.background = css;
  bgButton.textContent = 'Фон: ' + name;
  localStorage.setItem('bgMode', bgMode);
}
applyBackground();
bgButton.onclick = () => {
  const keys = Object.keys(BGS);
  bgMode = keys[(keys.indexOf(bgMode) + 1) % keys.length];
  applyBackground();
};

let bodyOn = localStorage.getItem('bodyOn') === '1';
const updateBodyButton = () => onOff(bodyButton, 'Руки и плечи', bodyOn);
updateBodyButton();
bodyButton.onclick = async () => {
  bodyOn = !bodyOn;
  localStorage.setItem('bodyOn', bodyOn ? '1' : '0');
  updateBodyButton();
  if (bodyOn) await loadPose(); else unloadPose();
};

// ======================= ПОКОЙ И КАЛИБРОВКА =======================
let neutral = {};
try { neutral = JSON.parse(localStorage.getItem('neutral')) ?? {}; } catch { neutral = {}; }
for (const key of BODY_KEYS) delete neutral[key];

function saveNeutral() {
  const saved = { ...neutral };
  for (const key of BODY_KEYS) delete saved[key];
  localStorage.setItem('neutral', JSON.stringify(saved));
}

let calibration = null;
calibrateButton.onclick = () => {
  calibrateButton.textContent = 'Расслабь лицо...';
  setTimeout(() => {
    calibration = { end: performance.now() + 2000, sums: {}, counts: {} };
    calibrateButton.textContent = 'Идёт замер...';
  }, 2000);
};
resetButton.onclick = () => {
  neutral = {};
  localStorage.removeItem('neutral');
};

const level = (shapes, name, range) =>
  Math.max(0, ((shapes[name] ?? 0) - (neutral[name] ?? 0)) / range - DEAD) / (1 - DEAD);

// ======================= МОДЕЛЬ VRM =======================
let vrm = null, faceMeshes = [], torsoBones = [], laptop = null;
const loader = new GLTFLoader();
loader.register((parser) => new VRMLoaderPlugin(parser));
const bone = (name) => vrm.humanoid.getNormalizedBoneNode(name);

$('fileInput').onchange = (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);

  loader.load(url, (gltf) => {
    if (vrm) {
      scene.remove(vrm.scene);
      VRMUtils.deepDispose(vrm.scene);
    }
    vrm = gltf.userData.vrm;
    VRMUtils.rotateVRM0(vrm);
    scene.add(vrm.scene);
    URL.revokeObjectURL(url);

    faceMeshes = [];
    vrm.scene.traverse((o) => {
      if (o.isMesh && o.morphTargetDictionary?.Fcl_MTH_Joy !== undefined) faceMeshes.push(o);
    });
    torsoBones = ['spine', 'chest', 'upperChest'].map(bone).filter(Boolean);
    setupRig();

    const fingers = ['left', 'right']
      .flatMap((s) => FINGERS.flatMap(([f, , parts]) => parts.map((p) => s + f + p)))
      .filter((n) => bone(n)).length;
    exprBox.textContent =
      'Кости пальцев: ' + fingers + ' из 30\nВзгляд: ' + (vrm.lookAt ? 'есть' : 'нет в модели') +
      '\nVRM ' + vrm.meta.metaVersion + ', кусков лица: ' + faceMeshes.length;
  }, undefined, (error) => {
    console.error(error);
    alert('Не удалось загрузить модель. Это точно файл .vrm?');
  });
};

function setExpr(name, target, up, down) {
  const e = vrm.expressionManager;
  e.setValue(name, approach(e.getValue(name) ?? 0, target, up, down));
}

// Форма сетки ставится на все куски лица сразу
function setMorph(name, target) {
  let next;
  for (const mesh of faceMeshes) {
    const i = mesh.morphTargetDictionary[name];
    if (i === undefined) continue;
    next ??= approach(mesh.morphTargetInfluences[i], target);
    mesh.morphTargetInfluences[i] = next;
  }
}

// Если в модели есть формы с _L и _R, стороны двигаются отдельно, иначе вместе
function pairMorph(name, left, right) {
  if (faceMeshes[0]?.morphTargetDictionary[name + '_L'] !== undefined) {
    setMorph(name + '_L', right);   // зеркало: левая сторона модели повторяет правую сторону человека
    setMorph(name + '_R', left);
  } else {
    setMorph(name, (left + right) / 2);
  }
}

// ======================= ПОВОРОТЫ КОСТЕЙ =======================
const euler = new THREE.Euler(), worldQ = new THREE.Quaternion();
const localQ = new THREE.Quaternion(), parentQ = new THREE.Quaternion();
const rot = (x, y, z) => worldQ.setFromEuler(euler.set(x, y, z, 'YXZ'));

// Поворот задан в мире, повороты родителей учитываются сами
function steer(node, qWorld, smoothing) {
  if (!node?.parent) return;
  node.parent.getWorldQuaternion(parentQ);
  localQ.copy(parentQ).invert().multiply(qWorld).multiply(vrm.scene.quaternion);
  node.quaternion.slerp(localQ, smoothing);
}

// ======================= КАМЕРА И ТРЕКЕРЫ =======================
const MODELS = 'https://storage.googleapis.com/mediapipe-models/';
let faceTracker = null, poseTracker = null, handTracker = null, fileset = null, poseLoading = false;
let pose = null, body = null, hands = {}, poseFrame = 0, lastTrackerError = null;

// Создаёт трекер на видеокарте, а если не вышло, то на процессоре
async function createTracker(Cls, modelPath, extra) {
  for (const delegate of ['GPU', 'CPU']) {
    try {
      return await Cls.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODELS + modelPath, delegate },
        runningMode: 'VIDEO',
        ...extra
      });
    } catch (error) {
      lastTrackerError = error;
      console.warn('Трекер не запустился на ' + delegate, error);
    }
  }
  return null;
}

async function loadPose() {
  if (!fileset || poseTracker || poseLoading) return;
  poseLoading = true;
  bodyButton.textContent = 'Загрузка тела...';
  poseTracker = await createTracker(PoseLandmarker, 'pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task', { numPoses: 1 });
  handTracker = await createTracker(HandLandmarker, 'hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
    { numHands: 2, minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3, minTrackingConfidence: 0.3 });
  poseLoading = false;
  updateBodyButton();
}

function unloadPose() {
  poseTracker?.close();
  handTracker?.close();
  poseTracker = handTracker = pose = body = null;
  hands = {};
}

const stopStream = (stream) => stream?.getTracks().forEach((t) => t.stop());
function stopCamera() {
  stopStream(video.srcObject);
  video.srcObject = null;
}

// Пробует режимы и все найденные камеры, при неудаче ждёт и повторяет
async function openCamera() {
  const modes = [
    { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
    { width: { ideal: 640 }, height: { ideal: 480 } },
    {}
  ];
  let lastError;
  for (let round = 0; round < 2; round++) {
    const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    const ids = [undefined, ...devices.filter((d) => d.kind === 'videoinput' && d.deviceId).map((d) => d.deviceId)];
    for (const id of ids) {
      for (const mode of modes) {
        try {
          return await navigator.mediaDevices.getUserMedia({ video: id ? { ...mode, deviceId: { exact: id } } : mode });
        } catch (error) {
          lastError = error;
          if (error.name === 'NotAllowedError' || error.name === 'SecurityError') throw error;
        }
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
  throw lastError;
}

const BUSY = 'Камеру, скорее всего, занимает другое приложение или вкладка (OBS, Zoom, Discord). Закрой их, перезагрузи страницу и нажми ещё раз.';
const DENIED = 'Нет доступа к камере. Разреши её для этого сайта и перезагрузи страницу.';
const NONE = 'Камера не найдена. Проверь, что она подключена.';
const CAMERA_ERRORS = {
  NotReadableError: BUSY, AbortError: BUSY, NotAllowedError: DENIED,
  SecurityError: DENIED, NotFoundError: NONE, OverconstrainedError: NONE
};

cameraButton.onclick = async () => {
  let stage = 'включение камеры';
  try {
    cameraButton.disabled = true;
    cameraButton.textContent = 'Загрузка...';
    stopCamera();
    video.srcObject = await openCamera();

    stage = 'запуск видео';
    await video.play();

    stage = 'загрузка файлов трекинга';
    fileset = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');

    stage = 'запуск трекера лица';
    faceTracker = await createTracker(FaceLandmarker, 'face_landmarker/face_landmarker/float16/1/face_landmarker.task',
      { numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true });
    if (!faceTracker) throw new Error('трекер лица не запустился: ' + lastTrackerError?.message);

    cameraButton.textContent = 'Камера включена';
    stage = 'запуск трекера тела';
    if (bodyOn) await loadPose();
  } catch (error) {
    console.error('Этап: ' + stage, error);
    stopCamera();
    cameraButton.disabled = false;
    cameraButton.textContent = 'Включить камеру';
    alert((CAMERA_ERRORS[error?.name] ?? 'Не получилось включить камеру или трекинг.') +
      '\n\nЭтап: ' + stage + '\nПричина: ' + (error?.name ?? '') + ' ' + (error?.message ?? ''));
  }
};

// ======================= ГОЛОВА =======================
const tmpMatrix = new THREE.Matrix4(), tmpPos = new THREE.Vector3();
const tmpQuat = new THREE.Quaternion(), tmpScale = new THREE.Vector3();
const headTarget = { yaw: 0, pitch: 0, roll: 0 };
let lastFaceTime = 0, lastHeadZ;

function readHead(result) {
  const m = result.facialTransformationMatrixes?.[0];
  if (!m) return null;
  tmpMatrix.fromArray(m.data).decompose(tmpPos, tmpQuat, tmpScale);
  euler.setFromQuaternion(tmpQuat, 'YXZ');
  return { headYaw: euler.y, headPitch: euler.x, headRoll: euler.z, headX: tmpPos.x, headY: tmpPos.y, headZ: tmpPos.z };
}

// Слишком большие углы считаем сбоем и пропускаем
function updateHeadTarget(shapes) {
  const yaw = shapes.headYaw - (neutral.headYaw ?? 0);
  const pitch = shapes.headPitch - (neutral.headPitch ?? 0);
  const roll = shapes.headRoll - (neutral.headRoll ?? 0);
  if (Math.abs(yaw) > MAX_VALID.yaw || Math.abs(pitch) > MAX_VALID.pitch || Math.abs(roll) > MAX_VALID.roll) return;
  headTarget.yaw = limit(yaw * YAW_SIGN, MAX_ANGLE.yaw);
  headTarget.pitch = limit(pitch * PITCH_SIGN, MAX_ANGLE.pitch);
  headTarget.roll = limit(roll * ROLL_SIGN, MAX_ANGLE.roll);
}

function applyHead(smoothing) {
  for (const [name, share] of [['neck', NECK_SHARE], ['head', 1]]) {
    steer(bone(name), rot(headTarget.pitch * share, headTarget.yaw * share, headTarget.roll * share), smoothing);
  }
}

// Положение всей модели по положению лица
const posTarget = new THREE.Vector3();
function applyBodyPosition(shapes) {
  for (const k of ['headX', 'headY', 'headZ']) neutral[k] ??= shapes[k];
  posTarget.set(
    limit((shapes.headX - neutral.headX) * POS_SIGN.x * POS_GAIN.x, POS_MAX.x),
    limit((shapes.headY - neutral.headY) * POS_SIGN.y * POS_GAIN.y, POS_MAX.y) * (sit.on ? 0 : 1),
    limit((shapes.headZ - neutral.headZ) * POS_SIGN.z * POS_GAIN.z, POS_MAX.z)
  );
  vrm.scene.position.lerp(posTarget, POS_SMOOTH);
}

// ======================= ТЕЛО: ПОЗА, ПЛЕЧИ, КОРПУС =======================
// Зеркало: левая сторона модели повторяет правую сторону человека
const SIDES = [
  { name: 'Left', side: 1, ids: [12, 14, 16], gap: 'gapRight' },
  { name: 'Right', side: -1, ids: [11, 13, 15], gap: 'gapLeft' }
];
const part = ({ name }, bonePart) => bone(name.toLowerCase() + bonePart);

// Зазор плечо-ухо (для плеч) и углы линии плеч (для корпуса)
function readBody() {
  const p = pose.image, w = pose.world;
  if (!vis(p[11]) || !vis(p[12])) return null;
  const W = video.videoWidth, H = video.videoHeight;
  const width = Math.hypot((p[11].x - p[12].x) * W, (p[11].y - p[12].y) * H);
  if (width < 20) return null;

  const result = {
    torsoRoll: Math.atan2((p[11].y - p[12].y) * H, (p[11].x - p[12].x) * W),
    torsoYaw: Math.atan2(w[11].z - w[12].z, w[11].x - w[12].x)
  };
  if (vis(p[7]) && vis(p[8])) {
    result.gapLeft = ((p[11].y - p[7].y) * H) / width;
    result.gapRight = ((p[12].y - p[8].y) * H) / width;
  }
  return result;
}

function updatePose() {
  if (++poseFrame % POSE_EVERY !== 0) return;
  const now = performance.now(), t = now / 1000;
  const r = poseTracker?.detectForVideo(video, now);
  const h = handTracker?.detectForVideo(video, now);

  if (r?.landmarks.length && r.worldLandmarks.length) {
    pose = { image: r.landmarks[0], world: r.worldLandmarks[0] };
    for (const i of [11, 12, 13, 14, 15, 16]) for (const a of 'xyz') pose.world[i][a] = smooth(i + a, pose.world[i][a], t);
    body = readBody();
    if (body) for (const k in body) {
      body[k] = smooth(k, body[k], t);
      neutral[k] ??= body[k];
    }
  } else {
    pose = body = null;
  }

  // Сторона руки: по ближайшему запястью из позы, а если позы нет, по метке трекера
  hands = {};
  h?.worldLandmarks.forEach((lm, i) => {
    let name = h.handedness[i][0].categoryName;
    if (pose) {
      const w = h.landmarks[i][0];
      const dist = (j) => Math.hypot(w.x - pose.image[j].x, w.y - pose.image[j].y);
      name = dist(16) < dist(15) ? 'Left' : 'Right';   // запястье 16 управляет левой рукой модели
    }
    hands[name] = lm;
  });
}

// Корпус: наклон вперёд-назад от расстояния до камеры, вбок и поворот от линии плеч
const torso = { pitch: 0, yaw: 0, roll: 0 };
function updateTorsoTarget() {
  const dz = lastHeadZ === undefined ? 0 : dead(lastHeadZ - neutral.headZ, TORSO_PITCH_DEAD);
  torso.pitch = limit(dz * TORSO_PITCH_GAIN * TORSO_PITCH_SIGN, TORSO_MAX.pitch);
  torso.roll = torso.yaw = 0;
  if (body) {
    torso.roll = limit(dead(body.torsoRoll - neutral.torsoRoll, TORSO_DEAD) * TORSO_ROLL_SIGN, TORSO_MAX.roll);
    torso.yaw = limit(dead(body.torsoYaw - neutral.torsoYaw, TORSO_DEAD) * TORSO_YAW_SIGN, TORSO_MAX.yaw);
  }
}

function applyTorso() {
  torsoBones.forEach((node, i) => {
    const share = (i + 1) / torsoBones.length;
    steer(node, rot(torso.pitch * share, torso.yaw * share, torso.roll * share), TORSO_SMOOTH);
  });
}

function applyShoulder(s) {
  const angle = body && body[s.gap] !== undefined
    ? limit(dead(neutral[s.gap] - body[s.gap], SHOULDER_DEAD) * SHOULDER_GAIN, SHOULDER_MAX) : 0;
  steer(part(s, 'Shoulder'), rot(0, 0, s.side * angle * SHOULDER_SIGN), SHOULDER_SMOOTH);
}

// ======================= РУКА И ЗАПЯСТЬЕ =======================
const V = () => new THREE.Vector3(), Q = () => new THREE.Quaternion(), M = () => new THREE.Matrix4();
const armRest = V(), armWant = V(), dirUpper = V(), dirLower = V();
const upperQ = Q(), lowerQ = Q(), handQ = Q(), relQ = Q(), twistQ = Q(), IDENTITY = Q();
const handF = V(), handS = V(), restF = V(), restS = V(), basisN = V(), matA = M(), matB = M();

const setDirection = (a, b, out) =>
  out.set((b.x - a.x) * ARM_SIGN.x, (b.y - a.y) * ARM_SIGN.y, (b.z - a.z) * ARM_SIGN.z);

function dirToQuat(side, dir, out) {
  if (dir.lengthSq() < 1e-6) return out.identity();
  return out.setFromUnitVectors(armRest.set(side, 0, 0), armWant.copy(dir).normalize());
}

// Матрица осей из направления «вдоль ладони» f и «поперёк» s (s после вызова строго перпендикулярен f)
function basis(f, s, m) {
  f.normalize();
  basisN.crossVectors(f, s).normalize();
  s.crossVectors(basisN, f);
  return m.makeBasis(f, s, basisN);
}

// Ориентация ладони: от запястья к среднему пальцу и от мизинца к указательному.
// Покой (T-поза): пальцы вдоль руки, большой палец вперёд
function wristQuat(lm, side, out) {
  basis(setDirection(lm[0], lm[9], handF), setDirection(lm[17], lm[5], handS), matA);
  basis(restF.set(side, 0, 0), restS.set(0, 0, 1), matB);
  return out.setFromRotationMatrix(matA.multiply(matB.invert()));
}

function applyArm(s) {
  const { side, ids: [sh, el, wr] } = s, lm = hands[s.name];
  let upperOk = false, lowerOk = false;
  if (pose) {
    const img = pose.image, wd = pose.world;
    upperOk = vis(img[sh]) && vis(img[el]);
    lowerOk = upperOk && vis(img[wr]);
    if (upperOk) setDirection(wd[sh], wd[el], dirUpper);
    if (lowerOk) setDirection(wd[el], wd[wr], dirLower);
  }
  if (!upperOk) dirUpper.set(side * ARM_REST_OUT, -1, 0);   // спокойная поза: руки вниз
  if (!lowerOk) dirLower.copy(dirUpper);
  dirToQuat(side, dirUpper, upperQ);
  dirToQuat(side, dirLower, lowerQ);

  let wristTarget = lowerQ;   // нет кисти: ладонь просто следует за предплечьем
  if (lm) {
    wristTarget = wristQuat(lm, side, handQ);
    // Скручивание кисти делим между предплечьем и запястьем, чтобы запястье не перекручивалось
    relQ.copy(lowerQ).invert().multiply(handQ);
    twistQ.set(relQ.x, 0, 0, relQ.w).normalize().slerp(IDENTITY, 1 - TWIST_SHARE);
    lowerQ.multiply(twistQ);
  }
  steer(part(s, 'UpperArm'), upperQ, ARM_SMOOTH);
  steer(part(s, 'LowerArm'), lowerQ, ARM_SMOOTH);
  steer(part(s, 'Hand'), wristTarget, ARM_SMOOTH);
}

// ======================= ПАЛЬЦЫ =======================
// Сгиб сустава = угол между соседними отрезками пальца. Разведение считается в системе координат ладони
const va = V(), vb = V();
const seg = (lm, p, k, v) => setDirection(lm[p[k]], lm[p[k + 1]], v);
const spreadAngle = (v) => Math.atan2(v.dot(handS), v.dot(handF));

function applyFingers(s) {
  const { side } = s, lm = hands[s.name], flip = vrm.meta.metaVersion === '0' ? -1 : 1;
  for (const [finger, start, parts] of FINGERS) {
    const thumb = finger === 'Thumb', p = [0, start, start + 1, start + 2, start + 3];
    parts.forEach((jointName, j) => {
      let curl = fist ? 1.2 : sit.on ? SIT_POSE.fingerCurl : 0.15, spread = 0;
      if (lm && !fist && !sit.on) {
        seg(lm, p, j, va);
        seg(lm, p, j + 1, vb);
        curl = limit(va.angleTo(vb) - (thumb ? THUMB.rest[j] : FINGER_DEAD), FINGER_MAX, 0);
        if (!thumb && j === 0) spread = limit(spreadAngle(vb) - spreadAngle(va), SPREAD_MAX);
      }
      if (finger === 'Index' && j === 0) fingerCurl = curl;
      const q = thumb
        ? rot(0, side * THUMB.y * curl, -side * flip * THUMB.z * curl)
        : rot(0, -side * spread, -side * flip * curl);
      bone(s.name.toLowerCase() + finger + jointName)?.quaternion.slerp(q, FINGER_SMOOTH);
    });
  }
}

// ======================= РОТ: КАМЕРА + МИКРОФОН =======================
// Камера говорит, ОТКРЫТ ли рот (и не даёт «хмммм» с закрытым ртом открыть его).
// Микрофон уточняет форму гласной и усредняется с камерой по величине открытия, когда ты говоришь.
// Нет камеры или лица в кадре: рот открывается по громкости звука.
const mouth = { jaw: null, pucker: 0 };   // данные камеры, null = камеры нет
const audio = { on: false, ctx: null, analyser: null, stream: null, wave: null, spec: null, volume: 0 };

async function startAudio() {
  audio.stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false }
  });
  audio.ctx = new AudioContext();
  await audio.ctx.resume();
  audio.analyser = audio.ctx.createAnalyser();
  audio.analyser.fftSize = 1024;
  audio.analyser.smoothingTimeConstant = 0.4;
  audio.ctx.createMediaStreamSource(audio.stream).connect(audio.analyser);   // в динамики не выводим, иначе эхо
  audio.wave = new Float32Array(audio.analyser.fftSize);
  audio.spec = new Uint8Array(audio.analyser.frequencyBinCount);
}

function stopAudio() {
  stopStream(audio.stream);
  audio.ctx?.close();
  audio.stream = audio.ctx = audio.analyser = null;
  audio.volume = 0;
}

// Центр масс спектра в полосе [lo, hi] Гц: грубая оценка форманты
function centroid([lo, hi]) {
  const hz = audio.ctx.sampleRate / audio.analyser.fftSize;
  let sum = 0, weight = 0;
  for (let i = Math.ceil(lo / hz); i <= Math.floor(hi / hz); i++) {
    const w = Math.max(0, audio.spec[i] - AUDIO.floor);
    sum += w * i * hz;
    weight += w;
  }
  return weight > 0 ? sum / weight : (lo + hi) / 2;
}
const norm = (v, [min, max]) => clamp01((v - min) / (max - min));

// Обновляет громкость и возвращает веса гласных (в сумме 1)
function readVoice() {
  audio.analyser.getFloatTimeDomainData(audio.wave);
  audio.volume = voiceRange.level(Math.sqrt(audio.wave.reduce((s, v) => s + v * v, 0) / audio.wave.length));
  audio.analyser.getByteFrequencyData(audio.spec);
  const f1 = norm(centroid(AUDIO.f1), AUDIO.f1Range);   // F1 высокая = рот открыт
  const f2 = norm(centroid(AUDIO.f2), AUDIO.f2Range);   // F2 высокая = «и/э»
  const v = { aa: f1, ee: (1 - f1) * f2, ou: (1 - f1) * (1 - f2), oh: (1 - Math.abs(f1 - 0.5) * 2) * (1 - f2) };
  const total = v.aa + v.ee + v.ou + v.oh;
  for (const k in v) v[k] /= total;
  return v;
}

function applyMouth() {
  const voiceVowels = audio.on && audio.analyser ? readVoice() : null;
  const cam = mouth.jaw, vol = audio.volume;
  let amp = cam ?? (voiceVowels ? vol : 0);
  const vowels = { aa: 1, ee: 0, ou: 0, oh: 0 };

  if (voiceVowels) {
    const voice = clamp01(vol * MOUTH.trust);   // 0 = тишина, 1 = уверенный голос
    if (cam !== null) {
      // Говоришь: открытие = среднее камеры и громкости. Рот закрыт (cam ≈ 0): звук его не открывает
      const mean = (cam + vol) / 2;
      amp = (cam + (mean - cam) * voice) * clamp01(cam * MOUTH.gate);
    }
    for (const k in vowels) vowels[k] += (voiceVowels[k] - vowels[k]) * voice;
  }
  for (const k in vowels) {
    const target = k === 'ou' ? Math.max(vowels.ou * amp, mouth.pucker) : vowels[k] * amp;   // губы трубочкой видит камера
    setExpr(k, target, MOUTH.up, MOUTH.down);
  }
}

micButton.onclick = async () => {
  if (audio.on) {
    audio.on = false;
    stopAudio();
    onOff(micButton, 'Звук рта', false);
    return;
  }
  try {
    micButton.disabled = true;
    await startAudio();
    audio.on = true;
    onOff(micButton, 'Звук рта', true);
  } catch (error) {
    console.error(error);
    alert('Не удалось включить микрофон: ' + (error?.name ?? '') + ' ' + (error?.message ?? ''));
  } finally {
    micButton.disabled = false;
  }
};

// ======================= ПРИМЕНЯЕМ ЛИЦО =======================
let debugCounter = 0;

function applyFace(result) {
  const shapes = {}, t = performance.now() / 1000;
  for (const c of result.faceBlendshapes[0].categories) shapes[c.categoryName] = c.score;
  const head = readHead(result);
  if (head) {
    for (const k in head) head[k] = smooth(k, head[k], t);
    Object.assign(shapes, head);
  }
  if (body) Object.assign(shapes, body);

  if (calibration) {
    for (const k in shapes) {
      calibration.sums[k] = (calibration.sums[k] ?? 0) + shapes[k];
      calibration.counts[k] = (calibration.counts[k] ?? 0) + 1;
    }
    if (performance.now() > calibration.end) {
      for (const k in calibration.sums) neutral[k] = calibration.sums[k] / calibration.counts[k];
      saveNeutral();
      calibration = null;
      calibrateButton.textContent = 'Калибровка';
    }
  }

  const g = (n) => (shapes[n] ?? 0) - (neutral[n] ?? 0);   // отклонение от покоя

  if (++debugCounter % 10 === 0) {
    debugBox.textContent = [
      ...['eyeBlinkLeft', 'eyeBlinkRight', 'jawOpen', 'mouthSmileLeft', 'mouthSmileRight', 'browInnerUp', 'browOuterUpLeft', 'browDownLeft']
        .map((n) => n + ': ' + fmt(shapes[n]) + ' (покой ' + fmt(neutral[n]) + ')'),
      'пик моргания L/R: ' + fmt(blinkRanges.Left.peak) + ' / ' + fmt(blinkRanges.Right.peak),
      'пик рта: ' + fmt(jawRange.peak) + ', пик голоса: ' + fmt(voiceRange.peak),
      'рот: камера ' + fmt(mouth.jaw) + ', звук ' + (audio.on ? fmt(audio.volume) : 'выкл'),
      'дистанция: ' + fmt(shapes.headZ) + ' см',
      'тело: ' + (body ? 'видно' : 'не видно'),
      'кисти: ' + (handTracker ? Object.keys(hands).join(' ') || 'не вижу' : 'трекер не запущен'),
      'сгиб указательного: ' + fmt(fingerCurl) + (fist ? ' (тест F)' : ''),
      'плечи зазор L/R: ' + fmt(body?.gapLeft) + ' / ' + fmt(body?.gapRight) + ' (покой ' + fmt(neutral.gapLeft) + ' / ' + fmt(neutral.gapRight) + ')',
      'корпус наклон/поворот: ' + fmt(body?.torsoRoll) + ' / ' + fmt(body?.torsoYaw)
    ].join('\n');
  }

  // Моргание: закрывается мгновенно, открывается плавно. Взгляд вниз не считается морганием
  for (const side of ['Left', 'Right']) {
    const base = Math.min(neutral['eyeBlink' + side] ?? 0, BLINK_MAX_BASE);
    const raw = (shapes['eyeBlink' + side] ?? 0) - base - BLINK_LOOKDOWN * Math.max(0, g('eyeLookDown' + side));
    setExpr('blink' + other(side), blinkRanges[side].level(raw), 1, 0.5);
  }

  // Зрачки
  if (vrm.lookAt) {
    const yaw = (g('eyeLookOutLeft') - g('eyeLookInLeft') + g('eyeLookInRight') - g('eyeLookOutRight')) / 2;
    const pitch = (g('eyeLookUpLeft') + g('eyeLookUpRight') - g('eyeLookDownLeft') - g('eyeLookDownRight')) / 2;
    vrm.lookAt.yaw = smooth('gazeYaw', yaw * GAZE.yaw, t);
    vrm.lookAt.pitch = smooth('gazePitch', pitch * GAZE.pitch, t);
  }

  // Рот: камера только запоминает данные, двигает рот applyMouth вместе со звуком
  mouth.jaw = jawRange.level((shapes.jawOpen ?? 0) - Math.min(neutral.jawOpen ?? 0, JAW_MAX_BASE));
  mouth.pucker = level(shapes, 'mouthPucker', RANGE.pucker);
  pairMorph('Fcl_MTH_Joy', level(shapes, 'mouthSmileLeft', RANGE.smile), level(shapes, 'mouthSmileRight', RANGE.smile));

  // Брови. «Домик» только когда внутренние края поднимаются сильнее внешних
  const inner = level(shapes, 'browInnerUp', RANGE.brow);
  const brow = (side) => {
    const up = level(shapes, 'browOuterUp' + side, RANGE.brow);
    return { Surprised: up, Angry: level(shapes, 'browDown' + side, RANGE.brow), Sorrow: (inner - up) * SORROW_GAIN };
  };
  const bl = brow('Left'), br = brow('Right');
  for (const k in bl) pairMorph('Fcl_BRW_' + k, bl[k], br[k]);

  if (head) {
    updateHeadTarget(shapes);
    applyBodyPosition(shapes);
    lastHeadZ = shapes.headZ;
  }
}

// ======================= ПОЗА «СИДЯ», НОУТБУК, ВЕТЕР =======================
const sit = { on: false, dirty: false, restHipsY: 0, thighLen: 0.4 };
const wind = { on: localStorage.getItem('windOn') === '1', joints: [] };
const windVec = new THREE.Vector3(), windTmp = new THREE.Vector3();
const updateWindButton = () => onOff(windButton, 'Ветер', wind.on);
updateWindButton();
windButton.onclick = () => {
  wind.on = !wind.on;
  localStorage.setItem('windOn', wind.on ? '1' : '0');
  updateWindButton();
};

sitButton.onclick = () => {
  sit.on = !sit.on;
  sitButton.textContent = 'Поза: ' + (sit.on ? 'сидя' : 'стоя');
  controls.enabled = sit.on;
  if (sit.on) {
    sit.dirty = true;
    pose = body = null;
    hands = {};
  }
  setView(sit.on ? 'sit' : 'stand');
};

// Ноутбук: основание, клавиатура и крышка, наклонённая назад. Экран смотрит на модель
function makeLaptop(L) {
  const w = L * LAPTOP.width, d = L * LAPTOP.depth, t = L * LAPTOP.thick, lidH = d * 0.9;
  const metal = new THREE.MeshStandardMaterial({ color: 0x9a9da3, metalness: 0.6, roughness: 0.4 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x1a1a1e, roughness: 0.7 });
  const box = (sx, sy, sz, mat, x, y, z) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
    m.position.set(x, y, z);
    return m;
  };
  const hinge = new THREE.Group();   // петля у дальнего от модели края
  hinge.position.set(0, t / 2, d / 2);
  hinge.rotation.x = LAPTOP.lean;
  hinge.add(box(w, lidH, t * 0.5, metal, 0, lidH / 2, 0), box(w * 0.94, lidH * 0.9, t * 0.2, dark, 0, lidH / 2, -t * 0.3));
  const group = new THREE.Group();
  group.add(box(w, t, d, metal, 0, 0, 0), box(w * 0.92, t * 0.2, d * 0.55, dark, 0, t / 2, -d * 0.15), hinge);
  group.visible = false;
  return group;
}

// Запоминаем размеры, исходную физику (ветер) и делаем ноутбук
function setupRig() {
  vrm.scene.updateMatrixWorld(true);
  const world = (name) => bone(name).getWorldPosition(new THREE.Vector3());
  sit.thighLen = world('leftUpperLeg').distanceTo(world('leftLowerLeg')) || 0.4;
  sit.restHipsY = bone('hips')?.position.y ?? 0;
  sit.dirty = false;

  // Кости ниже уровня таза считаем юбкой: к ним ветер сидя не применяется
  const hipsY = world('hips').y;
  wind.joints = [...(vrm.springBoneManager?.joints ?? [])].map((j) => ({
    s: j.settings,
    dir: j.settings.gravityDir.clone(),
    power: j.settings.gravityPower,
    lower: j.bone.getWorldPosition(tmpPos).y < hipsY * SKIRT_Y
  }));

  if (laptop) {
    scene.remove(laptop);
    VRMUtils.deepDispose(laptop);
  }
  laptop = makeLaptop(sit.thighLen);
  scene.add(laptop);
}

function placeLaptop() {
  if (!laptop) return;
  laptop.visible = sit.on;
  if (!sit.on) return;
  bone('hips').getWorldPosition(tmpPos);
  laptop.position.set(tmpPos.x, tmpPos.y + sit.thighLen * LAPTOP.up, tmpPos.z + sit.thighLen * LAPTOP.forward);
}

function applySit() {
  const hips = bone('hips');
  if (hips) hips.position.y += (sit.restHipsY * SIT_POSE.hipsHeight - hips.position.y) * SIT_SMOOTH;
  torsoBones.forEach((node, i) => steer(node, rot(SIT_POSE.lean * (i + 1) / torsoBones.length, 0, 0), SIT_SMOOTH));

  for (const s of SIDES) {
    const under = s.side === 1;   // левая нога снизу, правая сверху
    steer(part(s, 'UpperLeg'), rot(SIT_POSE.thighPitch, s.side * SIT_POSE.thighYaw, 0), SIT_SMOOTH);
    steer(part(s, 'LowerLeg'), rot(under ? SIT_POSE.shinPitchUnder : SIT_POSE.shinPitchOver, s.side * SIT_POSE.shinYaw, 0), SIT_SMOOTH);
    steer(part(s, 'Foot'), rot(SIT_POSE.footPitch, -s.side * SIT_POSE.footYaw, 0), SIT_SMOOTH);
    steer(part(s, 'Shoulder'), rot(0, 0, 0), SIT_SMOOTH);

    const [ux, uy, uz] = SIT_POSE.upperArm, [lx, ly, lz] = SIT_POSE.lowerArm;
    dirToQuat(s.side, dirUpper.set(ux * s.side, uy, uz), upperQ);
    dirToQuat(s.side, dirLower.set(lx * s.side, ly, lz), lowerQ);
    steer(part(s, 'UpperArm'), upperQ, SIT_SMOOTH);
    steer(part(s, 'LowerArm'), lowerQ, SIT_SMOOTH);
    steer(part(s, 'Hand'), lowerQ, SIT_SMOOTH);
  }
  sit.dirty = true;
}

// Вернуть ноги и таз на место после вставания
function restoreSit() {
  if (!sit.dirty) return;
  const hips = bone('hips');
  if (hips) hips.position.y += (sit.restHipsY - hips.position.y) * SIT_SMOOTH;
  const legs = SIDES.flatMap((s) => ['UpperLeg', 'LowerLeg', 'Foot'].map((n) => part(s, n)));
  legs.forEach((node) => steer(node, rot(0, 0, 0), SIT_SMOOTH));
  if (!hips || Math.abs(hips.position.y - sit.restHipsY) < 0.002) {
    if (hips) hips.position.y = sit.restHipsY;
    legs.forEach((node) => node?.quaternion.identity());
    sit.dirty = false;
  }
}

// Ветер добавляется к гравитации каждой косточки волос и одежды. Юбке сидя ветер не достаётся: её прижимает ноутбук
function applyWind(t) {
  const gust = 0.6 + 0.4 * Math.sin(t * 0.7) * Math.sin(t * 0.23 + 1);   // порывы
  windVec.set((0.3 + 0.7 * Math.sin(t * 1.3)) * gust, Math.sin(t * 2.1) * 0.15, 0.5 * Math.sin(t * 0.9 + 2) * gust).multiplyScalar(WIND.power);

  for (const { s, dir, power, lower } of wind.joints) {
    const pinned = sit.on && lower;
    windTmp.copy(dir).multiplyScalar(power * (pinned ? SIT_SKIRT_GRAVITY : 1));
    if (wind.on && !pinned) windTmp.add(windVec);
    const len = windTmp.length();
    s.gravityPower = len;
    s.gravityDir.copy(len > 1e-6 ? windTmp.divideScalar(len) : dir);
  }
}

// ======================= ГЛАВНЫЙ ЦИКЛ =======================
const clock = new THREE.Clock();
let lastVideoTime = -1, errorShown = false;

function track() {
  if (!(faceTracker && video.readyState >= 2 && video.currentTime !== lastVideoTime)) return;
  lastVideoTime = video.currentTime;

  if (bodyOn && !sit.on && (poseTracker || handTracker)) updatePose();   // тело первым: плечи и корпус свежие
  const result = faceTracker.detectForVideo(video, performance.now());
  if (vrm && result.faceBlendshapes.length) {
    lastFaceTime = performance.now();
    applyFace(result);
  }
}

function animate() {
  requestAnimationFrame(animate);
  try {
    track();
    if (vrm) {
      const now = performance.now();
      const noFace = !faceTracker || now - lastFaceTime > LOST_DELAY, faceLost = faceTracker && noFace;
      if (noFace) { mouth.jaw = null; mouth.pucker = 0; }   // камеры нет: рот ведёт только звук
      if (faceLost) {
        headTarget.yaw = headTarget.pitch = headTarget.roll = 0;
        lastHeadZ = undefined;
      }

      // Порядок важен: сначала туловище, потом то, что к нему прикреплено
      if (sit.on) {
        applySit();
      } else {
        restoreSit();
        updateTorsoTarget();
        applyTorso();
        SIDES.forEach(applyShoulder);
      }
      applyHead(faceLost ? LOST_SMOOTH : HEAD_SMOOTH);
      if (!sit.on) SIDES.forEach(applyArm);
      SIDES.forEach(applyFingers);   // после рук: нужна система координат ладони
      applyMouth();
      applyWind(now / 1000);
      placeLaptop();
    }
  } catch (e) {   // ошибка не должна замораживать модель
    if (!errorShown) {
      console.error('Ошибка:', e);
      errorShown = true;
    }
  }
  vrm?.update(clock.getDelta());
  if (controls.enabled) controls.update();
  renderer.render(scene, camera);
}
animate();
