import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import {
  createR6Avatar,
  loadOfficialRobloxAvatar,
  createAttachmentMarker,
  R6_ATTACHMENTS_DEFAULT,
} from '/static/r6_avatar.js';

const ALL_SLOTS = ['right_shoulder', 'hat', 'left_shoulder'];

const SLOT_LABELS = {
  hat: 'Hat',
  left_shoulder: 'Left Shoulder',
  right_shoulder: 'Right Shoulder',
};

const SLOT_COLORS_DARK = {
  hat: 0x38bdf8,
  left_shoulder: 0xa78bfa,
  right_shoulder: 0xf472b6,
};

const SLOT_COLORS_LIT = {
  hat: 0x0284c7,
  left_shoulder: 0x7c3aed,
  right_shoulder: 0xdb2777,
};

const rigRef = {
  headCenterY: 4.54,
  headHeight: 1.203,
  attachments: {
    hat: { ...R6_ATTACHMENTS_DEFAULT.hat, position: [...R6_ATTACHMENTS_DEFAULT.hat.position] },
    left_shoulder: { ...R6_ATTACHMENTS_DEFAULT.left_shoulder, position: [...R6_ATTACHMENTS_DEFAULT.left_shoulder.position] },
    right_shoulder: { ...R6_ATTACHMENTS_DEFAULT.right_shoulder, position: [...R6_ATTACHMENTS_DEFAULT.right_shoulder.position] },
  },
};
const WHEEL_ARM_DELAY_MS = 350;

const state = {
  configMeta: null,
  focusedSlot: 'hat',
  body_scale: 'classic',
  r6_theme: 'official_fbx',
  show_bounds: true,
  template_id: null,
  double_bubble: false,
  double_layout: 'align_tail',
  tail_side: 'bottom',
  auto_mirror_shoulder_tail: true,
  auto_scale_to_fit: true,
  text_style: 'textured',
  atlas_size: 2048,
  thumb_res: 150,
  auto_condense_text: true,
  layout_mode: 'wide',
  show_thumb_preview: true,
  sync_bubble_colors: true,
  cutout_id: null,
  cutout_enabled: false,
  cutout_anchor: 'top',
  cutout_target: 'overall',
  cutout_offset_x: 0.0,
  cutout_offset_y: 0.0,
  cutout_flip_x: false,
  placement_scope: 'hat',
  hat_cutout_anchor: 'top',
  hat_cutout_target: 'overall',
  hat_cutout_offset_x: 0.0,
  hat_cutout_offset_y: 0.0,
  hat_cutout_flip_x: false,
  hat_cutout_scale: null,
  cutout_back_mode: 'solid_back',
  cutout_rim_linked_to_border: true,
  cutout_crop: null,
  cutout_palette: [],
  cutout_preview_src: null,
  palette_target: 'b1-inner-color',
  light_mode: 'daylight',
  backdrop_mode: 'lit',
  slotStats: {},
  batchQueue: [],
};

// Undo / Redo History
const undoStack = [];
const redoStack = [];
const MAX_HISTORY = 100;
let isApplyingHistory = false;
let historyDebounce = null;

const TRACKED_INPUT_IDS = [
  'body-scale',
  'r6-theme',
  'auto-scale-fit',
  'auto-condense-text',
  'show-bounds',
  'auto-mirror-shoulders',
  'hat-clearance-y',
  'shoulder-gap-x',
  'tail-height-pct',
  'template-select',
  'double-layout',
  'double-gap-y',
  'double-offset-x',
  'font-select',
  'bubble-scale-x',
  'bubble-scale-y',
  'bubble-depth',
  'text-depth',
  'min-font-scale',
  'border-thickness',
  'corner-roundness',
  'padding-x',
  'padding-y',
  'line-spacing',
  'b1-text',
  'b2-text',
  'b1-font-size',
  'letter-spacing',
  'b1-text-scale-x',
  'b1-text-scale-y',
  'b1-border-color',
  'b1-inner-color',
  'b1-text-color',
  'sync-colors',
  'b2-border-color',
  'b2-inner-color',
  'b2-text-color',
  'cutout-enabled',
  'cutout-target',
  'cutout-scale',
  'cutout-embed',
  'cutout-rim-color',
];

function captureSnapshot() {
  const inputs = {};
  for (const id of TRACKED_INPUT_IDS) {
    const el = document.getElementById(id);
    if (!el) continue;
    inputs[id] = el.type === 'checkbox' ? el.checked : el.value;
  }
  return JSON.stringify({
    state: {
      focusedSlot: state.focusedSlot,
      body_scale: state.body_scale,
      r6_theme: state.r6_theme,
      show_bounds: state.show_bounds,
      template_id: state.template_id,
      double_bubble: state.double_bubble,
      double_layout: state.double_layout,
      tail_side: state.tail_side,
      auto_mirror_shoulder_tail: state.auto_mirror_shoulder_tail,
      auto_scale_to_fit: state.auto_scale_to_fit,
      text_style: state.text_style,
      atlas_size: state.atlas_size,
      auto_condense_text: state.auto_condense_text,
      layout_mode: state.layout_mode,
      sync_bubble_colors: state.sync_bubble_colors,
      cutout_id: state.cutout_id,
      cutout_enabled: state.cutout_enabled,
      cutout_anchor: state.cutout_anchor,
      cutout_target: state.cutout_target,
      cutout_offset_x: state.cutout_offset_x,
      cutout_offset_y: state.cutout_offset_y,
      cutout_flip_x: state.cutout_flip_x,
      placement_scope: state.placement_scope,
      hat_cutout_anchor: state.hat_cutout_anchor,
      hat_cutout_target: state.hat_cutout_target,
      hat_cutout_offset_x: state.hat_cutout_offset_x,
      hat_cutout_offset_y: state.hat_cutout_offset_y,
      hat_cutout_flip_x: state.hat_cutout_flip_x,
      hat_cutout_scale: state.hat_cutout_scale,
      cutout_back_mode: state.cutout_back_mode,
      cutout_rim_linked_to_border: state.cutout_rim_linked_to_border,
      cutout_crop: state.cutout_crop,
    },
    inputs,
  });
}

function updateUndoRedoButtons() {
  document.getElementById('btn-undo').disabled = undoStack.length <= 1;
  document.getElementById('btn-redo').disabled = redoStack.length === 0;
}

function pushHistoryNow() {
  if (isApplyingHistory) return;
  const snap = captureSnapshot();
  if (undoStack.length && undoStack[undoStack.length - 1] === snap) return;
  undoStack.push(snap);
  if (undoStack.length > MAX_HISTORY) undoStack.shift();
  redoStack.length = 0;
  updateUndoRedoButtons();
}

function pushHistoryDebounced(delay = 360) {
  if (isApplyingHistory) return;
  clearTimeout(historyDebounce);
  historyDebounce = setTimeout(pushHistoryNow, delay);
}

function applySnapshot(snapJson) {
  isApplyingHistory = true;
  try {
    const data = JSON.parse(snapJson);
    Object.assign(state, data.state);
    state.auto_scale_to_fit = true;
    for (const [id, val] of Object.entries(data.inputs)) {
      const el = document.getElementById(id);
      if (!el) continue;
      if (id === 'auto-scale-fit') {
        el.checked = true;
        continue;
      }
      if (el.type === 'checkbox') el.checked = Boolean(val);
      else el.value = val;
    }

    // Sync segmented buttons
    document.querySelectorAll('#slot-group .seg-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.slot === state.focusedSlot);
    });
    document.querySelectorAll('#bubble-mode-group .seg-btn').forEach((b) => {
      b.classList.toggle('active', (b.dataset.double === 'true') === state.double_bubble);
    });
    document.querySelectorAll('#tail-side-group .seg-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.tail === state.tail_side);
    });
    document.querySelectorAll('#cutout-anchor-group .seg-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.anchor === state.cutout_anchor);
    });
    document.querySelectorAll('#cutout-back-mode-group .seg-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.back === state.cutout_back_mode);
    });
    syncTextStyleUi();
    syncLayoutModeUi();
    for (const slot of ALL_SLOTS) {
      applyAccessoryMaterials(slotRigs[slot].modelHolder);
    }

    rebuildR6Avatar(state.r6_theme);
    syncColorHexInputs();
    syncSliderReadouts();
    syncDynamicVisibility();
    syncPlacementControlsUi();
    updateAllBoundsBoxes();
    updateTailRefGuide();
    schedulePreview(40);
  } finally {
    isApplyingHistory = false;
    updateUndoRedoButtons();
  }
}

function doUndo() {
  clearTimeout(historyDebounce);
  pushHistoryNow(); // ensure latest pending edit is saved before stepping back
  if (undoStack.length <= 1) return;
  const current = undoStack.pop();
  redoStack.push(current);
  applySnapshot(undoStack[undoStack.length - 1]);
  setStatus('Undid last change', 'pill-idle');
}

function doRedo() {
  if (!redoStack.length) return;
  const next = redoStack.pop();
  undoStack.push(next);
  applySnapshot(next);
  setStatus('Redid change', 'pill-idle');
}

// Three.js Scene
const container = document.getElementById('viewport');
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(42, container.clientWidth / Math.max(container.clientHeight, 1), 0.05, 120);
camera.position.set(0.0, 4.9, 10.6);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0.0, 4.2, 0.0);

let camAnim = null;
controls.addEventListener('start', () => {
  camAnim = null;
});

function animateCameraTo(pos, target, durationMs = 360) {
  camAnim = {
    startTime: performance.now(),
    duration: durationMs,
    fromPos: camera.position.clone(),
    toPos: new THREE.Vector3(pos[0], pos[1], pos[2]),
    fromTarget: controls.target.clone(),
    toTarget: new THREE.Vector3(target[0], target[1], target[2]),
  };
}

// Calibrated 360° Roblox Daylight Studio lighting rig
const ambientLight = new THREE.AmbientLight(0xffffff, 0.30);
scene.add(ambientLight);
const hemiLight = new THREE.HemisphereLight(0xffffff, 0xeef2f7, 0.42);
scene.add(hemiLight);
const keyLight = new THREE.DirectionalLight(0xffffff, 0.72);
keyLight.position.set(3, 6, 12);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xffffff, 0.35);
fillLight.position.set(-7, 2, 11);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xffffff, 0.85);
rimLight.position.set(0, 5, -12);
scene.add(rimLight);

// Ground grid at y = 0 (R6 avatar feet rest cleanly on y = 0)
let grid = new THREE.GridHelper(16, 16, 0x8c9bb0, 0xbcc7d6);
grid.position.y = 0;
scene.add(grid);

// +Z Front Direction indicator arrow on ground
const frontArrow = new THREE.ArrowHelper(
  new THREE.Vector3(0, 0, 1),
  new THREE.Vector3(0, 0.02, 1.1),
  1.3,
  0x38bdf8,
  0.26,
  0.16
);
scene.add(frontArrow);

// Subtle amber tail-level guide line across the head (Head Middle - 10% by default = y 4.42)
const tailGuideGeo = new THREE.BufferGeometry().setFromPoints([
  new THREE.Vector3(-2.8, 0.0, 0.0),
  new THREE.Vector3(2.8, 0.0, 0.0),
]);
const tailGuideMat = new THREE.LineDashedMaterial({
  color: 0xfbbf24,
  dashSize: 0.14,
  gapSize: 0.09,
  transparent: true,
  opacity: 0.5,
});
const tailGuideLine = new THREE.Line(tailGuideGeo, tailGuideMat);
tailGuideLine.computeLineDistances();
scene.add(tailGuideLine);

function updateTailRefGuide() {
  const pct = parseFloat(document.getElementById('tail-height-pct').value) || 0;
  const tailY = rigRef.headCenterY + (pct / 100.0) * rigRef.headHeight;
  tailGuideLine.position.y = tailY;
  tailGuideLine.visible = state.show_bounds;
  document.getElementById('tail-height-val').textContent = `${pct >= 0 ? '+' : ''}${pct}% (y=${tailY.toFixed(2)})`;
}

// Reference Avatar (uses official uploaded BlockyCharacter.fbx directly for both visuals & attachments)
let avatarGroup = null;
let avatarLoadToken = 0;

function clearAvatarGroup() {
  if (avatarGroup) {
    scene.remove(avatarGroup);
    if (avatarGroup.userData.dispose) avatarGroup.userData.dispose();
    avatarGroup = null;
  }
}

function rebuildR6Avatar(theme) {
  const token = ++avatarLoadToken;
  clearAvatarGroup();
  if (theme === 'hidden') return;

  if (theme === 'official_fbx') {
    loadOfficialRobloxAvatar()
      .then((res) => {
        if (token !== avatarLoadToken) {
          if (res.group.userData.dispose) res.group.userData.dispose();
          return;
        }
        clearAvatarGroup();
        avatarGroup = res.group;
        scene.add(avatarGroup);

        // Snap slot rigs, bounding boxes, and tail guide directly to BlockyCharacter.fbx itself!
        rigRef.attachments = res.attachments;
        rigRef.headCenterY = res.headCenterY;
        rigRef.headHeight = res.headHeight;
        syncAttachmentPositions();
        updateAllBoundsBoxes();
        updateTailRefGuide();
      })
      .catch((err) => {
        console.warn('Official BlockyCharacter.fbx failed to load; falling back to minimal dummy:', err);
        if (token !== avatarLoadToken) return;
        clearAvatarGroup();
        avatarGroup = createR6Avatar('dummy');
        scene.add(avatarGroup);
      });
    return;
  }

  avatarGroup = createR6Avatar('dummy');
  scene.add(avatarGroup);
}
rebuildR6Avatar(state.r6_theme);

// Simultaneous 3-slot accessory rigs (EXACT FIXED Attachment-centered bounding boxes!)
const slotRigs = {};
for (const slot of ALL_SLOTS) {
  const att = R6_ATTACHMENTS_DEFAULT[slot];
  const root = new THREE.Group();
  root.position.set(att.position[0], att.position[1], att.position[2]);
  root.name = `SlotRig_${slot}`;

  const marker = createAttachmentMarker(att.color);
  root.add(marker);

  const modelHolder = new THREE.Group();
  root.add(modelHolder);

  const boundsHolder = new THREE.Group();
  boundsHolder.position.set(0, 0, 0); // ALWAYS strictly centered at Attachment (0, 0, 0)!
  root.add(boundsHolder);

  scene.add(root);
  slotRigs[slot] = { root, marker, modelHolder, boundsHolder };
}

function getSlotAttachmentPos(slot) {
  const spec = rigRef.attachments?.[slot] || state.configMeta?.r6_attachments?.[slot] || R6_ATTACHMENTS_DEFAULT[slot];
  return spec.position || [0, 4, 0];
}

function syncAttachmentPositions() {
  for (const slot of ALL_SLOTS) {
    const p = getSlotAttachmentPos(slot);
    slotRigs[slot].root.position.set(p[0], p[1], p[2]);
  }
}

function updateAllBoundsBoxes() {
  for (const slot of ALL_SLOTS) {
    const rig = slotRigs[slot];
    while (rig.boundsHolder.children.length) {
      const c = rig.boundsHolder.children[0];
      rig.boundsHolder.remove(c);
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }

    rig.boundsHolder.visible = state.show_bounds;
    rig.boundsHolder.position.set(0, 0, 0); // Exact Attachment-centered Roblox Studio box
    const spec = state.configMeta?.bounds?.[state.body_scale]?.[slot];
    if (!spec) continue;
    const [bw, bh, bd] = spec.size;
    const stats = state.slotStats[slot];
    const ok = stats ? stats.within_bounds : true;
    const isFocused = slot === state.focusedSlot;

    const activeSlotColors = state.backdrop_mode === 'lit' ? SLOT_COLORS_LIT : SLOT_COLORS_DARK;
    const color = ok ? activeSlotColors[slot] : 0xef4444;
    const boxGeo = new THREE.BoxGeometry(bw, bh, bd);
    const edges = new THREE.EdgesGeometry(boxGeo);
    const line = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: isFocused ? 0.95 : 0.30,
      })
    );
    const fill = new THREE.Mesh(
      boxGeo,
      new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: isFocused ? 0.05 : 0.012,
        depthWrite: false,
        side: THREE.BackSide,
      })
    );

    rig.boundsHolder.add(line);
    rig.boundsHolder.add(fill);
  }
}

function getSlotModelCenterWorld(slot) {
  const att = getSlotAttachmentPos(slot);
  const po = state.slotStats[slot]?.placement_offset || [0, 0.7, 0];
  return [att[0] + po[0], att[1] + po[1], att[2] + po[2]];
}

function focusCameraOn(preset, durationMs = 380) {
  if (preset === 'all') {
    animateCameraTo([0.0, 4.9, 10.6], [0.0, 4.2, 0.0], durationMs);
    return;
  }
  if (preset === 'distance') {
    animateCameraTo([0.0, 4.6, 13.5], [0.0, 4.1, 0.0], durationMs);
    return;
  }
  if (preset === 'front') {
    const c = getSlotModelCenterWorld(state.focusedSlot);
    animateCameraTo([c[0], c[1], c[2] + 4.4], c, durationMs);
    return;
  }
  if (preset === 'side') {
    const c = getSlotModelCenterWorld(state.focusedSlot);
    const sideX = state.focusedSlot === 'right_shoulder' ? -4.5 : 4.5;
    animateCameraTo([c[0] + sideX, c[1] + 0.1, c[2]], c, durationMs);
    return;
  }
  if (preset === 'back') {
    const c = getSlotModelCenterWorld(state.focusedSlot);
    animateCameraTo([c[0], c[1] + 0.2, c[2] - 4.8], c, durationMs);
    return;
  }
  const target = getSlotModelCenterWorld(preset);
  if (preset === 'hat') {
    animateCameraTo([0.0, target[1] + 0.2, 4.6], target, durationMs);
  } else if (preset === 'left_shoulder') {
    animateCameraTo([target[0] + 0.7, target[1] + 0.15, 4.4], target, durationMs);
  } else if (preset === 'right_shoulder') {
    animateCameraTo([target[0] - 0.7, target[1] + 0.15, 4.4], target, durationMs);
  }
}

document.querySelectorAll('.cam-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const cam = btn.dataset.cam;
    if (ALL_SLOTS.includes(cam)) {
      setFocusedSlot(cam, true);
    } else {
      focusCameraOn(cam);
    }
  });
});

function setFocusedSlot(slot, doFocusCam = true) {
  state.focusedSlot = slot;
  document.querySelectorAll('#slot-group .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.slot === slot);
  });
  updateAllBoundsBoxes();
  updateStatsHud();
  renderCatalogThumbnail();
  if (doFocusCam) focusCameraOn(slot);
}

// WASD + QE Camera Movement Controls
const pressedKeys = new Set();
const _fwd = new THREE.Vector3();
const _right = new THREE.Vector3();
const _move = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0);

function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName?.toLowerCase();
  if (tag === 'textarea' || tag === 'select') return true;
  if (tag === 'input') {
    const t = (el.type || 'text').toLowerCase();
    return !['checkbox', 'radio', 'button', 'color', 'range'].includes(t);
  }
  return false;
}

window.addEventListener('keydown', (e) => {
  // Global Undo / Redo shortcuts (Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y)
  if ((e.ctrlKey || e.metaKey) && !e.altKey) {
    const k = e.key.toLowerCase();
    if (k === 'z' && !e.shiftKey) {
      if (!isTypingTarget(document.activeElement)) {
        e.preventDefault();
        doUndo();
      }
      return;
    }
    if ((k === 'z' && e.shiftKey) || k === 'y') {
      if (!isTypingTarget(document.activeElement)) {
        e.preventDefault();
        doRedo();
      }
      return;
    }
  }

  if (isTypingTarget(document.activeElement)) return;
  const code = e.code;
  if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ShiftLeft', 'ShiftRight'].includes(code)) {
    pressedKeys.add(code);
    camAnim = null;
  }
});

window.addEventListener('keyup', (e) => {
  pressedKeys.delete(e.code);
});

window.addEventListener('blur', () => {
  pressedKeys.clear();
});

// Focused Slider Mouse-Wheel Incremental Tweaking with 350ms Scroll Detect Delay
const sidebarEl = document.querySelector('.sidebar');
let lastSidebarScrollTs = 0;
let focusedSlider = null;
let sliderFocusTs = 0;
let armTimer = null;

function clearArmedSlider() {
  clearTimeout(armTimer);
  document.querySelectorAll('input[type="range"].wheel-armed').forEach((s) => s.classList.remove('wheel-armed'));
}

function scheduleArmSlider(slider) {
  clearArmedSlider();
  if (!slider) return;
  armTimer = setTimeout(() => {
    if (document.activeElement === slider && performance.now() - Math.max(sliderFocusTs, lastSidebarScrollTs) >= WHEEL_ARM_DELAY_MS - 10) {
      slider.classList.add('wheel-armed');
    }
  }, WHEEL_ARM_DELAY_MS);
}

sidebarEl.addEventListener('scroll', () => {
  lastSidebarScrollTs = performance.now();
  clearArmedSlider();
  if (focusedSlider && document.activeElement === focusedSlider) {
    scheduleArmSlider(focusedSlider);
  }
}, { passive: true });

document.querySelectorAll('input[type="range"]').forEach((slider) => {
  slider.addEventListener('focus', () => {
    focusedSlider = slider;
    sliderFocusTs = performance.now();
    scheduleArmSlider(slider);
  });
  slider.addEventListener('blur', () => {
    if (focusedSlider === slider) focusedSlider = null;
    clearArmedSlider();
  });
  slider.addEventListener('wheel', (e) => {
    const now = performance.now();
    const elapsed = now - Math.max(sliderFocusTs, lastSidebarScrollTs);
    if (document.activeElement !== slider || elapsed < WHEEL_ARM_DELAY_MS) {
      // Allow normal sidebar scrolling during the 350ms detect delay or when unfocused!
      return;
    }
    e.preventDefault();
    const step = parseFloat(slider.step) || 0.01;
    const min = parseFloat(slider.min);
    const max = parseFloat(slider.max);
    const cur = parseFloat(slider.value);
    const dir = e.deltaY < 0 ? 1 : -1;
    const mult = e.shiftKey ? 5 : 1;
    const decimals = (slider.step.split('.')[1] || '').length;
    const next = Math.min(max, Math.max(min, Number((cur + dir * step * mult).toFixed(decimals))));
    if (next !== cur) {
      slider.value = String(next);
      slider.dispatchEvent(new Event('input', { bubbles: true }));
      pushHistoryDebounced(300);
    }
  }, { passive: false });
});

// Render loop with WASD + QE movement
let lastFrameTime = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastFrameTime) / 1000);
  lastFrameTime = now;

  // Apply WASD / QE camera flight
  if (
    pressedKeys.has('KeyW') || pressedKeys.has('KeyS') ||
    pressedKeys.has('KeyA') || pressedKeys.has('KeyD') ||
    pressedKeys.has('KeyQ') || pressedKeys.has('KeyE')
  ) {
    const fast = pressedKeys.has('ShiftLeft') || pressedKeys.has('ShiftRight');
    const speed = (fast ? 10.5 : 4.5) * dt;
    camera.getWorldDirection(_fwd);
    _right.crossVectors(_fwd, _up).normalize();
    _move.set(0, 0, 0);

    if (pressedKeys.has('KeyW')) _move.add(_fwd);
    if (pressedKeys.has('KeyS')) _move.sub(_fwd);
    if (pressedKeys.has('KeyD')) _move.add(_right);
    if (pressedKeys.has('KeyA')) _move.sub(_right);
    if (pressedKeys.has('KeyE')) _move.y += 1;
    if (pressedKeys.has('KeyQ')) _move.y -= 1;

    if (_move.lengthSq() > 0) {
      _move.normalize().multiplyScalar(speed);
      camera.position.add(_move);
      controls.target.add(_move);
    }
  } else if (camAnim) {
    const t = Math.min(1, (now - camAnim.startTime) / camAnim.duration);
    const ease = 1 - Math.pow(1 - t, 3);
    camera.position.lerpVectors(camAnim.fromPos, camAnim.toPos, ease);
    controls.target.lerpVectors(camAnim.fromTarget, camAnim.toTarget, ease);
    if (t >= 1) camAnim = null;
  }

  controls.update();
  renderer.render(scene, camera);
}
requestAnimationFrame(animate);

window.addEventListener('resize', () => {
  const w = container.clientWidth;
  const h = Math.max(container.clientHeight, 1);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
});

const gltfLoader = new GLTFLoader();

function setStatus(text, cls = 'pill-idle') {
  const el = document.getElementById('status-pill');
  el.textContent = text;
  el.className = `pill ${cls}`;
}

function buildConfigPayload(overrideSlot = null) {
  const b1FontId = document.getElementById('font-select').value || null;
  const b1Border = document.getElementById('b1-border-color').value;
  const b1Inner = document.getElementById('b1-inner-color').value;
  const b1Text = document.getElementById('b1-text-color').value;
  const sync = state.sync_bubble_colors;

  const bubbleDepth = parseFloat(document.getElementById('bubble-depth').value);
  const textDepth = parseFloat(document.getElementById('text-depth').value);
  const minFontScale = parseFloat(document.getElementById('min-font-scale').value);
  const sharedBubbleProps = {
    font_id: b1FontId,
    font_size: parseFloat(document.getElementById('b1-font-size').value),
    letter_spacing: parseFloat(document.getElementById('letter-spacing').value),
    text_scale_x: parseFloat(document.getElementById('b1-text-scale-x').value),
    text_scale_y: parseFloat(document.getElementById('b1-text-scale-y').value),
    min_font_scale: minFontScale,
    text_style: state.text_style,
    bubble_scale_x: parseFloat(document.getElementById('bubble-scale-x').value),
    bubble_scale_y: parseFloat(document.getElementById('bubble-scale-y').value),
    bubble_depth: bubbleDepth,
    text_depth: textDepth,
    border_thickness: parseFloat(document.getElementById('border-thickness').value),
    corner_roundness: parseFloat(document.getElementById('corner-roundness').value),
    padding_x: parseFloat(document.getElementById('padding-x').value),
    padding_y: parseFloat(document.getElementById('padding-y').value),
    line_spacing: parseFloat(document.getElementById('line-spacing').value),
  };

  return {
    slot: overrideSlot || state.focusedSlot,
    body_scale: state.body_scale,
    template_id: state.template_id || null,
    double_bubble: state.double_bubble,
    double_layout: state.double_layout,
    double_gap_y: parseFloat(document.getElementById('double-gap-y').value),
    double_offset_x: parseFloat(document.getElementById('double-offset-x').value),
    tail_side: state.tail_side,
    auto_mirror_shoulder_tail: state.auto_mirror_shoulder_tail,
    auto_scale_to_fit: state.auto_scale_to_fit,
    auto_condense_text: state.auto_condense_text,
    layout_mode: state.layout_mode,
    atlas_size: state.atlas_size,
    sync_bubble_colors: sync,
    hat_clearance_y: parseFloat(document.getElementById('hat-clearance-y').value),
    shoulder_gap_x: parseFloat(document.getElementById('shoulder-gap-x').value),
    tail_height_pct: parseFloat(document.getElementById('tail-height-pct').value),
    bubble_1: {
      ...sharedBubbleProps,
      text: document.getElementById('b1-text').value || ' ',
      border_color: b1Border,
      inner_color: b1Inner,
      text_color: b1Text,
    },
    bubble_2: {
      ...sharedBubbleProps,
      text: document.getElementById('b2-text').value || ' ',
      border_color: sync ? b1Border : document.getElementById('b2-border-color').value,
      inner_color: sync ? b1Inner : document.getElementById('b2-inner-color').value,
      text_color: sync ? b1Text : document.getElementById('b2-text-color').value,
    },
    cutout: {
      enabled: state.cutout_enabled && Boolean(state.cutout_id),
      cutout_id: state.cutout_id,
      anchor: state.cutout_anchor,
      target: state.cutout_target,
      offset_x: state.cutout_offset_x,
      offset_y: state.cutout_offset_y,
      scale: parseFloat(document.getElementById('cutout-scale').value),
      thickness: 0.045,
      fusion_embed: parseFloat(document.getElementById('cutout-embed').value),
      flip_x: state.cutout_flip_x,
      back_mode: state.cutout_back_mode,
      rim_color: document.getElementById('cutout-rim-color').value,
    },
    hat_cutout: {
      anchor: state.hat_cutout_anchor,
      target: state.hat_cutout_target,
      offset_x: state.hat_cutout_offset_x,
      offset_y: state.hat_cutout_offset_y,
      flip_x: state.hat_cutout_flip_x,
      scale: state.hat_cutout_scale,
    },
  };
}

function base64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function applyAccessoryMaterials(rootObj) {
  const useUnlit = state.light_mode === 'unlit';
  const faceSide = state.cutout_back_mode === 'cull_back' ? THREE.FrontSide : THREE.DoubleSide;
  rootObj.traverse((obj) => {
    if (!obj.isMesh || !obj.material) return;
    const prevMat = obj.material;
    const map = prevMat.map || null;
    if (map) {
      map.colorSpace = THREE.SRGBColorSpace;
      map.needsUpdate = true;
    }

    if (useUnlit) {
      if (!prevMat.isMeshBasicMaterial) {
        obj.material = new THREE.MeshBasicMaterial({
          map,
          color: 0xffffff,
          side: faceSide,
        });
        prevMat.dispose();
      } else {
        prevMat.color.setHex(0xffffff);
        if (prevMat.side !== faceSide) {
          prevMat.side = faceSide;
          prevMat.needsUpdate = true;
        }
      }
    } else {
      if (!prevMat.isMeshStandardMaterial) {
        obj.material = new THREE.MeshStandardMaterial({
          map,
          color: 0xffffff,
          roughness: 0.90,
          metalness: 0.0,
          side: faceSide,
        });
        prevMat.dispose();
      } else {
        prevMat.color.setHex(0xffffff);
        prevMat.roughness = 0.90;
        prevMat.metalness = 0.0;
        if (prevMat.side !== faceSide) {
          prevMat.side = faceSide;
          prevMat.needsUpdate = true;
        }
      }
    }
  });
}

function applyLightMode(mode) {
  state.light_mode = mode;
  document.querySelectorAll('#light-mode-group .hud-seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.light === mode);
  });

  if (mode === 'soft') {
    ambientLight.intensity = 0.20;
    hemiLight.intensity = 0.32;
    keyLight.intensity = 0.90;
    fillLight.intensity = 0.22;
    rimLight.intensity = 0.65;
  } else {
    // Both 'daylight' and 'unlit' (avatar stays evenly lit in daylight)
    ambientLight.intensity = 0.30;
    hemiLight.intensity = 0.42;
    keyLight.intensity = 0.72;
    fillLight.intensity = 0.35;
    rimLight.intensity = 0.85;
  }

  for (const slot of ALL_SLOTS) {
    applyAccessoryMaterials(slotRigs[slot].modelHolder);
  }
  renderCatalogThumbnail();
}

function applyBackdropMode(mode) {
  state.backdrop_mode = mode;
  document.querySelectorAll('#backdrop-mode-group .hud-seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.bg === mode);
  });

  const vpWrap = document.querySelector('.viewport-wrap');
  vpWrap.classList.remove('bg-lit', 'bg-mid', 'bg-dark');
  vpWrap.classList.add(`bg-${mode}`);

  const gridColors = {
    lit: [0x8c9bb0, 0xbcc7d6],
    mid: [0x556070, 0x6f7b8e],
    dark: [0x334155, 0x1e293b],
  }[mode] || [0x8c9bb0, 0xbcc7d6];

  scene.remove(grid);
  if (grid.geometry) grid.geometry.dispose();
  if (grid.material) {
    if (Array.isArray(grid.material)) grid.material.forEach((m) => m.dispose());
    else grid.material.dispose();
  }
  grid = new THREE.GridHelper(16, 16, gridColors[0], gridColors[1]);
  grid.position.y = 0;
  scene.add(grid);

  tailGuideMat.color.setHex(mode === 'lit' ? 0xd97706 : 0xfbbf24);
  tailGuideMat.opacity = mode === 'lit' ? 0.68 : 0.50;
  updateAllBoundsBoxes();
}

function loadGlbIntoSlot(slot, glbBase64, stats) {
  const rig = slotRigs[slot];
  const buf = base64ToArrayBuffer(glbBase64);
  gltfLoader.parse(buf, '', (gltf) => {
    while (rig.modelHolder.children.length) {
      const c = rig.modelHolder.children[0];
      rig.modelHolder.remove(c);
      c.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          if (obj.material.map) obj.material.map.dispose();
          obj.material.dispose();
        }
      });
    }
    applyAccessoryMaterials(gltf.scene);
    // Place model at exact backend-computed Attachment offset (bounds box stays FIXED at 0,0,0!)
    const po = stats.placement_offset || [0, 0, 0];
    rig.modelHolder.position.set(po[0], po[1], po[2]);
    rig.modelHolder.add(gltf.scene);
    if (slot === state.focusedSlot) {
      renderCatalogThumbnail();
    }
  });
}

// Live Local Roblox Catalog Thumbnail Preview (complete bbox, 93.5% occupancy, low-perspective FOV=25)
let thumbRT = null;
let thumbRTSize = 0;
let thumbCam = null;
let thumbOffscreen = null;
let thumbOffCtx = null;
const _thumbBox = new THREE.Box3();
const _thumbSize = new THREE.Vector3();
const _thumbCenter = new THREE.Vector3();

function renderCatalogThumbnail() {
  if (!state.show_thumb_preview) return;
  const outCanvas = document.getElementById('thumb-canvas');
  const rig = slotRigs[state.focusedSlot];
  if (!outCanvas || !rig || !rig.modelHolder.children.length) return;

  const displayRes = Number(state.thumb_res) || 150;
  const rtRes = Math.min(1024, Math.max(300, displayRes === 768 ? 768 : displayRes * 2));
  if (!thumbRT || thumbRTSize !== rtRes) {
    if (thumbRT) thumbRT.dispose();
    thumbRT = new THREE.WebGLRenderTarget(rtRes, rtRes, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
    });
    thumbRTSize = rtRes;
    thumbOffscreen = document.createElement('canvas');
    thumbOffscreen.width = rtRes;
    thumbOffscreen.height = rtRes;
    thumbOffCtx = thumbOffscreen.getContext('2d');
  }
  if (!thumbCam) {
    thumbCam = new THREE.PerspectiveCamera(25, 1.0, 0.05, 50);
  }
  if (outCanvas.width !== displayRes || outCanvas.height !== displayRes) {
    outCanvas.width = displayRes;
    outCanvas.height = displayRes;
  }

  rig.modelHolder.updateMatrixWorld(true);
  _thumbBox.setFromObject(rig.modelHolder);
  if (_thumbBox.isEmpty()) return;
  _thumbBox.getSize(_thumbSize);
  _thumbBox.getCenter(_thumbCenter);

  // Target ~93.5% occupancy across complete accessory bounding box (bubble + tail + cutout)
  const maxXY = Math.max(_thumbSize.x, _thumbSize.y, 0.25);
  const halfFov = THREE.MathUtils.degToRad(thumbCam.fov * 0.5);
  const dist = (maxXY / 0.935) / (2.0 * Math.tan(halfFov)) + _thumbSize.z * 0.5;
  thumbCam.position.set(_thumbCenter.x, _thumbCenter.y, _thumbCenter.z + dist);
  thumbCam.lookAt(_thumbCenter);
  thumbCam.updateProjectionMatrix();

  // Save scene visibility & background so main viewport stays untouched
  const prevAvatarVis = avatarGroup ? avatarGroup.visible : false;
  const prevGridVis = grid.visible;
  const prevArrowVis = frontArrow.visible;
  const prevTailVis = tailGuideLine.visible;
  const prevBg = scene.background;
  const prevSlotStates = ALL_SLOTS.map((s) => ({
    s,
    modelVis: slotRigs[s].modelHolder.visible,
    boundsVis: slotRigs[s].boundsHolder.visible,
    markerVis: slotRigs[s].marker.visible,
  }));

  try {
    if (avatarGroup) avatarGroup.visible = false;
    grid.visible = false;
    frontArrow.visible = false;
    tailGuideLine.visible = false;
    for (const s of ALL_SLOTS) {
      slotRigs[s].boundsHolder.visible = false;
      slotRigs[s].marker.visible = false;
      slotRigs[s].modelHolder.visible = s === state.focusedSlot;
    }
    scene.background = new THREE.Color(0xc6c6c6);

    const prevRT = renderer.getRenderTarget();
    const prevColorSpace = renderer.outputColorSpace;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.setRenderTarget(thumbRT);
    renderer.clear();
    renderer.render(scene, thumbCam);
    renderer.setRenderTarget(prevRT);
    renderer.outputColorSpace = prevColorSpace;

    const pixels = new Uint8Array(rtRes * rtRes * 4);
    renderer.readRenderTargetPixels(thumbRT, 0, 0, rtRes, rtRes, pixels);

    // Flip Y from WebGL bottom-left origin to 2D canvas top-left origin
    const imgData = thumbOffCtx.createImageData(rtRes, rtRes);
    const dst = imgData.data;
    const rowBytes = rtRes * 4;
    for (let y = 0; y < rtRes; y++) {
      const srcOff = (rtRes - 1 - y) * rowBytes;
      const dstOff = y * rowBytes;
      dst.set(pixels.subarray(srcOff, srcOff + rowBytes), dstOff);
    }
    thumbOffCtx.putImageData(imgData, 0, 0);

    const outCtx = outCanvas.getContext('2d');
    outCtx.imageSmoothingEnabled = true;
    outCtx.imageSmoothingQuality = 'high';
    outCtx.clearRect(0, 0, displayRes, displayRes);
    outCtx.drawImage(thumbOffscreen, 0, 0, displayRes, displayRes);
  } finally {
    if (avatarGroup) avatarGroup.visible = prevAvatarVis;
    grid.visible = prevGridVis;
    frontArrow.visible = prevArrowVis;
    tailGuideLine.visible = prevTailVis;
    scene.background = prevBg;
    for (const st of prevSlotStates) {
      slotRigs[st.s].modelHolder.visible = st.modelVis;
      slotRigs[st.s].boundsHolder.visible = st.boundsVis;
      slotRigs[st.s].marker.visible = st.markerVis;
    }
  }
}

function updateStatsHud() {
  const fSlot = state.focusedSlot;
  const stats = state.slotStats[fSlot];
  const spec = state.configMeta?.bounds?.[state.body_scale]?.[fSlot];
  const label = SLOT_LABELS[fSlot] || fSlot;

  document.getElementById('hud-focus').textContent = `Focused: ${label}`;
  if (spec) {
    const [bw, bh, bd] = spec.size;
    document.getElementById('bounds-hint').textContent =
      `Exact Attachment boxes live · 98.5% safety cap · Focused: ${label} (${bw.toFixed(2)} × ${bh.toFixed(2)} × ${bd.toFixed(2)} studs) · Export origin: (0,0,0)`;
  }

  if (!stats) return;
  document.getElementById('hud-dims').textContent =
    `${stats.width.toFixed(2)} × ${stats.height.toFixed(2)} × ${stats.depth.toFixed(3)} studs` +
    (stats.scale_applied < 0.999 ? ` (${(stats.scale_applied * 100).toFixed(0)}%)` : '');
  const readEl = document.getElementById('hud-readability');
  if (readEl) {
    if (stats.effective_text_height > 0) {
      readEl.classList.remove('hidden');
      const gradeMap = {
        clear: { label: 'Clear', cls: 'pill-ok', tip: 'Crisp and readable from Roblox third-person distance (≥ 0.24 studs tall).' },
        readable: { label: 'Readable', cls: 'pill-idle', tip: 'Readable close/mid range (0.19–0.24 studs). Shorten text or split into 2 lines for even sharper distance visibility.' },
        small: { label: 'Small', cls: 'pill-err', tip: 'Small at Roblox gameplay distance (< 0.19 studs). Try shorter text, 2 lines, borderless mode, or a smaller top cutout.' },
      };
      const info = gradeMap[stats.readability_grade] || gradeMap.readable;
      readEl.textContent = `Text: ${stats.effective_text_height.toFixed(2)}u · ${info.label}`;
      readEl.className = `hud-pill ${info.cls}`;
      readEl.title = info.tip;
    } else {
      readEl.classList.add('hidden');
    }
  }
  document.getElementById('hud-tris').textContent =
    `${stats.triangles.toLocaleString()} / ${stats.max_triangles.toLocaleString()} tris`;

  // Update live 150x150 Catalog Thumbnail analytical metrics
  const mText = document.getElementById('thumb-metric-text');
  const mFill = document.getElementById('thumb-metric-fill');
  const mCon = document.getElementById('thumb-metric-contrast');
  if (mText && mFill && mCon) {
    if (stats.effective_text_height > 0) {
      const px = stats.thumbnail_text_px || 0;
      mText.textContent = `Text: ${px.toFixed(1)}px (${stats.thumbnail_grade})`;
      mText.className = `thumb-metric-row ${px >= 18.5 ? 'metric-ok' : (px >= 14.5 ? 'metric-fair' : 'metric-bad')}`;
    } else {
      mText.textContent = 'Text: standalone';
      mText.className = 'thumb-metric-row';
    }
    const fill = stats.thumbnail_fill_pct || 0;
    mFill.textContent = `Square Fill: ${fill.toFixed(0)}%`;
    mFill.className = `thumb-metric-row ${fill >= 58 ? 'metric-ok' : (fill >= 42 ? 'metric-fair' : 'metric-bad')}`;
    const cr = stats.contrast_ratio || 0;
    const wcag = cr >= 7.0 ? 'AAA' : (cr >= 4.5 ? 'AA' : (cr >= 3.0 ? 'AA-Lg' : 'Low'));
    mCon.textContent = `Contrast: ${cr.toFixed(1)}:1 (${wcag})`;
    mCon.className = `thumb-metric-row ${cr >= 4.5 ? 'metric-ok' : (cr >= 3.0 ? 'metric-fair' : 'metric-bad')}`;
    const mAtlas = document.getElementById('thumb-metric-atlas');
    if (mAtlas) {
      const asz = stats.atlas_size || 2048;
      const uvPct = typeof stats.uv_utilization_pct === 'number' ? stats.uv_utilization_pct.toFixed(0) : '0';
      const thPx = stats.text_texel_height ? ` · ${stats.text_texel_height}px txt` : '';
      mAtlas.textContent = `Atlas: ${asz} · ${uvPct}% UV${thPx}`;
    }
  }

  // Update live 3K/4K triangle budget meter
  const triFill = document.getElementById('tri-fill');
  if (triFill) {
    const pct = Math.min(100, (stats.triangles / Math.max(1, stats.max_triangles)) * 100);
    triFill.style.width = `${pct.toFixed(1)}%`;
    if (stats.triangles > stats.max_triangles) {
      triFill.style.background = '#ef4444';
    } else if (stats.triangles > (stats.target_base_triangles || 3000)) {
      triFill.style.background = '#f59e0b';
    } else {
      triFill.style.background = '#10b981';
    }
  }

  const allReady = ALL_SLOTS.every((s) => state.slotStats[s]?.is_upload_ready);
  const readyEl = document.getElementById('hud-ready');
  if (allReady) {
    readyEl.textContent = 'All 3 Ready';
    readyEl.className = 'hud-pill pill-ok';
    setStatus('All 3 Upload Ready', 'pill-ok');
  } else {
    readyEl.textContent = 'Check Limits';
    readyEl.className = 'hud-pill pill-err';
    setStatus('Limit Warning', 'pill-err');
  }

  const allWarnings = [];
  for (const s of ALL_SLOTS) {
    const st = state.slotStats[s];
    if (st?.warnings?.length) {
      for (const w of st.warnings) allWarnings.push(`[${SLOT_LABELS[s]}] ${w}`);
    }
  }
  const warnBox = document.getElementById('hud-warnings');
  if (allWarnings.length) {
    warnBox.innerHTML = allWarnings.map((w) => `• ${w}`).join('<br/>');
    warnBox.classList.remove('hidden');
  } else {
    warnBox.classList.add('hidden');
  }
}

let previewTimer = null;
function schedulePreview(delay = 200) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(refreshAllPreviews, delay);
}

let activeFetchId = 0;
async function refreshAllPreviews() {
  const fetchId = ++activeFetchId;
  setStatus('Building 3 slots…', 'pill-busy');
  const payload = buildConfigPayload();
  try {
    const res = await fetch('/api/preview-all', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Preview error');
    }
    const data = await res.json();
    if (fetchId !== activeFetchId) return;

    for (const slot of ALL_SLOTS) {
      const entry = data.slots?.[slot];
      if (!entry) continue;
      state.slotStats[slot] = entry.stats;
      loadGlbIntoSlot(slot, entry.glb_base64, entry.stats);
    }

    updateAllBoundsBoxes();
    updateStatsHud();
  } catch (err) {
    if (fetchId !== activeFetchId) return;
    setStatus('Error', 'pill-err');
    const warnBox = document.getElementById('hud-warnings');
    warnBox.textContent = err.message;
    warnBox.classList.remove('hidden');
  }
}

const sliderMap = [
  ['b1-font-size', 'b1-font-size-val', 2],
  ['letter-spacing', 'letter-spacing-val', 3],
  ['b1-text-scale-x', 'b1-text-scale-x-val', 2],
  ['b1-text-scale-y', 'b1-text-scale-y-val', 2],
  ['bubble-scale-x', 'bubble-scale-x-val', 2],
  ['bubble-scale-y', 'bubble-scale-y-val', 2],
  ['hat-clearance-y', 'hat-clear-val', 2],
  ['shoulder-gap-x', 'shoulder-gap-val', 2],
  ['bubble-depth', 'bubble-depth-val', 3],
  ['text-depth', 'text-depth-val', 3],
  ['min-font-scale', 'min-font-scale-val', 2],
  ['border-thickness', 'border-thick-val', 2],
  ['corner-roundness', 'corner-round-val', 2],
  ['padding-x', 'pad-x-val', 3],
  ['padding-y', 'pad-y-val', 3],
  ['line-spacing', 'line-space-val', 2],
  ['double-offset-x', 'double-offset-x-val', 2],
  ['cutout-scale', 'cutout-scale-val', 2],
  ['cutout-embed', 'cutout-embed-val', 3],
  ['bg-sensitivity', 'bg-sens-val', 2],
];

function syncSliderReadouts() {
  sliderMap.forEach(([id, valId, dec]) => {
    const el = document.getElementById(id);
    if (el) document.getElementById(valId).textContent = parseFloat(el.value).toFixed(dec);
  });
  const bxNum = document.getElementById('bubble-scale-x-num');
  const byNum = document.getElementById('bubble-scale-y-num');
  if (bxNum) bxNum.value = parseFloat(document.getElementById('bubble-scale-x').value).toFixed(2);
  if (byNum) byNum.value = parseFloat(document.getElementById('bubble-scale-y').value).toFixed(2);
  updateTailRefGuide();
}

function syncTextStyleUi() {
  document.querySelectorAll('#text-style-group .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.textStyle === state.text_style);
  });
  document.querySelectorAll('#atlas-size-group .seg-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.atlasSize) === Number(state.atlas_size));
  });
  const tdEl = document.getElementById('text-depth');
  if (tdEl) {
    const noDepth = state.text_style !== 'extruded';
    tdEl.disabled = noDepth;
    tdEl.closest('.slider-block')?.style.setProperty('opacity', noDepth ? '0.45' : '1');
  }
}

function syncLayoutModeUi() {
  document.querySelectorAll('#layout-mode-group .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.layoutMode === state.layout_mode);
  });
}

const ANCHOR_LABELS = {
  top: 'Top',
  bottom: 'Bottom',
  side: 'Side',
  ledge: 'Ledge',
  standalone: 'Only',
};

function getActivePlacement() {
  if (state.placement_scope === 'hat') {
    return {
      anchor: state.hat_cutout_anchor,
      target: state.hat_cutout_target,
      offset_x: state.hat_cutout_offset_x,
      offset_y: state.hat_cutout_offset_y,
      flip_x: state.hat_cutout_flip_x,
    };
  }
  return {
    anchor: state.cutout_anchor,
    target: state.cutout_target,
    offset_x: state.cutout_offset_x,
    offset_y: state.cutout_offset_y,
    flip_x: state.cutout_flip_x,
  };
}

function setActivePlacement(patch) {
  if (state.placement_scope === 'hat') {
    if ('anchor' in patch) state.hat_cutout_anchor = patch.anchor;
    if ('target' in patch) state.hat_cutout_target = patch.target;
    if ('offset_x' in patch) state.hat_cutout_offset_x = patch.offset_x;
    if ('offset_y' in patch) state.hat_cutout_offset_y = patch.offset_y;
    if ('flip_x' in patch) state.hat_cutout_flip_x = patch.flip_x;
  } else {
    if ('anchor' in patch) state.cutout_anchor = patch.anchor;
    if ('target' in patch) state.cutout_target = patch.target;
    if ('offset_x' in patch) state.cutout_offset_x = patch.offset_x;
    if ('offset_y' in patch) state.cutout_offset_y = patch.offset_y;
    if ('flip_x' in patch) state.cutout_flip_x = patch.flip_x;
  }
}

function syncPlacementControlsUi() {
  const isHat = state.placement_scope === 'hat';
  const cur = getActivePlacement();

  document.querySelectorAll('#placement-scope-group .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.scope === state.placement_scope);
  });
  document.querySelectorAll('#cutout-anchor-group .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.anchor === cur.anchor);
  });
  const targetSel = document.getElementById('cutout-target');
  if (targetSel) targetSel.value = cur.target;

  document.getElementById('cutout-target-wrap').classList.toggle('hidden', !state.double_bubble || cur.anchor === 'ledge');
  document.getElementById('side-nudge-wrap').classList.toggle('hidden', cur.anchor !== 'side' && cur.anchor !== 'ledge');
  document.getElementById('offset-x-val').textContent = `X: ${cur.offset_x.toFixed(2)}`;
  document.getElementById('offset-y-val').textContent = `Y: ${cur.offset_y.toFixed(2)}`;

  const flipBtn = document.getElementById('btn-flip-cutout');
  flipBtn.textContent = `⇄ Flip Cutout: ${cur.flip_x ? 'ON' : 'OFF'}`;
  flipBtn.classList.toggle('btn-active-flip', cur.flip_x);

  const hatScaleWrap = document.getElementById('hat-scale-wrap');
  const hatScaleEl = document.getElementById('hat-cutout-scale');
  const hatScaleVal = document.getElementById('hat-cutout-scale-val');
  const globalScaleEl = document.getElementById('cutout-scale');
  if (hatScaleWrap && hatScaleEl && hatScaleVal && globalScaleEl) {
    hatScaleWrap.classList.toggle('hidden', !isHat);
    if (state.hat_cutout_scale === null) {
      hatScaleEl.value = globalScaleEl.value;
      hatScaleVal.textContent = 'Auto';
    } else {
      hatScaleEl.value = Number(state.hat_cutout_scale).toFixed(2);
      hatScaleVal.textContent = Number(state.hat_cutout_scale).toFixed(2);
    }
  }

  const summary = document.getElementById('placement-summary');
  if (summary) {
    const hLbl = ANCHOR_LABELS[state.hat_cutout_anchor] || state.hat_cutout_anchor;
    const sLbl = ANCHOR_LABELS[state.cutout_anchor] || state.cutout_anchor;
    summary.textContent = `Hat: ${hLbl} · Shoulders: ${sLbl}`;
  }
}

function syncDynamicVisibility() {
  syncTextStyleUi();
  syncLayoutModeUi();
  document.getElementById('double-layout-wrap').classList.toggle('hidden', !state.double_bubble);
  document.getElementById('b2-text-wrap').classList.toggle('hidden', !state.double_bubble);
  document.getElementById('b2-colors-wrap').classList.toggle('hidden', !state.double_bubble);
  document.getElementById('b2-color-pickers').classList.toggle('hidden', state.sync_bubble_colors);
  syncPlacementControlsUi();

  const gapVal = parseFloat(document.getElementById('double-gap-y').value);
  document.getElementById('double-gap-val').textContent =
    gapVal < 0 ? `${gapVal.toFixed(3)} (fused)` : (gapVal === 0 ? '0.000 (touching)' : `+${gapVal.toFixed(3)} gap`);
}

// Minimal 4-Tab Inspector Switching
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('active', p.dataset.pane === target));
    document.querySelector('.sidebar').scrollTop = 0;
  });
});

function wireSegmented(containerId, attr, onSelect) {
  const el = document.getElementById(containerId);
  el.querySelectorAll('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      el.querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      onSelect(btn.dataset[attr]);
      syncDynamicVisibility();
      pushHistoryNow();
      schedulePreview(70);
    });
  });
}

async function loadInitialConfig() {
  const res = await fetch('/api/config');
  state.configMeta = await res.json();

  const fontSel = document.getElementById('font-select');
  fontSel.innerHTML = '';
  for (const f of state.configMeta.fonts) {
    const opt = document.createElement('option');
    opt.value = f.id;
    opt.textContent = f.name;
    opt.dataset.source = f.source || 'system';
    fontSel.appendChild(opt);
  }
  const impactOpt = Array.from(fontSel.options).find((o) => o.value.toLowerCase() === 'impact');
  if (impactOpt) fontSel.value = impactOpt.value;
  syncDeleteFontButton();

  const tplSel = document.getElementById('template-select');
  for (const t of state.configMeta.templates) {
    const opt = document.createElement('option');
    opt.value = t.id;
    opt.textContent = t.name;
    tplSel.appendChild(opt);
  }

  syncAttachmentPositions();
  syncColorHexInputs();
  syncSliderReadouts();
  applyBackdropMode(state.backdrop_mode);
  applyLightMode(state.light_mode);
  updateAllBoundsBoxes();
  syncDynamicVisibility();
  await refreshAllPreviews();
  focusCameraOn('all', 0);
  pushHistoryNow();
}

// Viewport lighting & backdrop pill switchers
document.querySelectorAll('#light-mode-group .hud-seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => applyLightMode(btn.dataset.light));
});
document.querySelectorAll('#backdrop-mode-group .hud-seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => applyBackdropMode(btn.dataset.bg));
});

// Undo / Redo buttons
document.getElementById('btn-undo').addEventListener('click', doUndo);
document.getElementById('btn-redo').addEventListener('click', doRedo);

// Slot buttons auto-focus the camera onto the selected model while all 3 stay rendered!
document.querySelectorAll('#slot-group .seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    setFocusedSlot(btn.dataset.slot, true);
    state.placement_scope = btn.dataset.slot === 'hat' ? 'hat' : 'shoulders';
    syncPlacementControlsUi();
    pushHistoryNow();
  });
});

document.querySelectorAll('#placement-scope-group .seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.placement_scope = btn.dataset.scope === 'shoulders' ? 'shoulders' : 'hat';
    syncPlacementControlsUi();
  });
});

document.getElementById('btn-copy-placement').addEventListener('click', () => {
  const cur = getActivePlacement();
  if (state.placement_scope === 'hat') {
    state.cutout_anchor = cur.anchor;
    state.cutout_target = cur.target;
    state.cutout_offset_x = cur.offset_x;
    state.cutout_offset_y = cur.offset_y;
    state.cutout_flip_x = cur.flip_x;
  } else {
    state.hat_cutout_anchor = cur.anchor;
    state.hat_cutout_target = cur.target;
    state.hat_cutout_offset_x = cur.offset_x;
    state.hat_cutout_offset_y = cur.offset_y;
    state.hat_cutout_flip_x = cur.flip_x;
  }
  syncPlacementControlsUi();
  pushHistoryNow();
  schedulePreview(60);
});

wireSegmented('bubble-mode-group', 'double', (v) => { state.double_bubble = (v === 'true'); });
wireSegmented('tail-side-group', 'tail', (v) => { state.tail_side = v; });
wireSegmented('cutout-anchor-group', 'anchor', (v) => {
  setActivePlacement({ anchor: v, offset_x: 0.0, offset_y: 0.0 });
});
wireSegmented('cutout-back-mode-group', 'back', (v) => {
  state.cutout_back_mode = v;
  for (const s of ALL_SLOTS) applyAccessoryMaterials(slotRigs[s].modelHolder);
});

document.getElementById('body-scale').addEventListener('change', (e) => {
  state.body_scale = e.target.value;
  updateAllBoundsBoxes();
  pushHistoryNow();
  schedulePreview(70);
});
document.getElementById('r6-theme').addEventListener('change', (e) => {
  state.r6_theme = e.target.value;
  rebuildR6Avatar(state.r6_theme);
  pushHistoryNow();
});
document.getElementById('show-bounds').addEventListener('change', (e) => {
  state.show_bounds = e.target.checked;
  updateAllBoundsBoxes();
  updateTailRefGuide();
  pushHistoryNow();
});
document.getElementById('auto-scale-fit').addEventListener('change', (e) => {
  e.target.checked = true;
  state.auto_scale_to_fit = true;
});
document.getElementById('auto-mirror-shoulders').addEventListener('change', (e) => {
  state.auto_mirror_shoulder_tail = e.target.checked;
  pushHistoryNow();
  schedulePreview(70);
});
document.getElementById('template-select').addEventListener('change', (e) => {
  state.template_id = e.target.value || null;
  pushHistoryNow();
  schedulePreview(70);
});
document.getElementById('double-layout').addEventListener('change', (e) => {
  state.double_layout = e.target.value;
  pushHistoryNow();
  schedulePreview(70);
});
document.getElementById('font-select').addEventListener('change', () => {
  pushHistoryNow();
  schedulePreview(70);
});
document.getElementById('cutout-target').addEventListener('change', (e) => {
  setActivePlacement({ target: e.target.value });
  syncPlacementControlsUi();
  pushHistoryNow();
  schedulePreview(70);
});

// Precision #HEX bidirectional color sync
function normalizeHex(raw) {
  if (!raw) return null;
  let s = String(raw).trim().replace(/^#/, '');
  if (/^[0-9a-fA-F]{3}$/.test(s)) {
    s = s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
  }
  if (!/^[0-9a-fA-F]{6}$/.test(s)) return null;
  return `#${s.toLowerCase()}`;
}

function rgbToHex(r, g, b) {
  return `#${r.toString(16).padStart(2, '0')}${g.toString(16).padStart(2, '0')}${b.toString(16).padStart(2, '0')}`;
}

function syncColorHexInputs() {
  document.querySelectorAll('.hex-input').forEach((hexEl) => {
    const colorEl = document.getElementById(hexEl.dataset.colorFor);
    if (colorEl) hexEl.value = colorEl.value.toUpperCase();
  });
}

function syncCutoutRimToBorder(hex) {
  if (!state.cutout_rim_linked_to_border) return;
  const norm = normalizeHex(hex);
  const rimEl = document.getElementById('cutout-rim-color');
  if (!norm || !rimEl) return;
  rimEl.value = norm;
  const rimHexEl = document.querySelector('.hex-input[data-color-for="cutout-rim-color"]');
  if (rimHexEl) rimHexEl.value = norm.toUpperCase();
}

function applyHexToColorInput(colorId, hex, recordNow = true) {
  const norm = normalizeHex(hex);
  const colorEl = document.getElementById(colorId);
  if (!norm || !colorEl) return;
  colorEl.value = norm;
  const hexEl = document.querySelector(`.hex-input[data-color-for="${colorId}"]`);
  if (hexEl) hexEl.value = norm.toUpperCase();
  if (colorId === 'b1-border-color') {
    syncCutoutRimToBorder(norm);
  } else if (colorId === 'cutout-rim-color') {
    const borderHex = document.getElementById('b1-border-color')?.value || '';
    state.cutout_rim_linked_to_border = (norm.toLowerCase() === borderHex.toLowerCase());
  }
  if (recordNow) pushHistoryNow();
  else pushHistoryDebounced(320);
  schedulePreview(70);
}

// Color Preset Chips
const COLOR_PRESETS = {
  classic: { border: '#111827', inner: '#ffffff', text: '#111827', thick: 0.04 },
  imsg_blue: { border: '#007aff', inner: '#007aff', text: '#ffffff', thick: 0.00 },
  imsg_gray: { border: '#e9e9eb', inner: '#e9e9eb', text: '#111827', thick: 0.00 },
  dark: { border: '#334155', inner: '#111827', text: '#ffffff', thick: 0.03 },
};
document.querySelectorAll('.chip-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const p = COLOR_PRESETS[btn.dataset.preset];
    if (!p) return;
    document.getElementById('b1-border-color').value = p.border;
    document.getElementById('b1-inner-color').value = p.inner;
    document.getElementById('b1-text-color').value = p.text;
    document.getElementById('border-thickness').value = p.thick.toFixed(2);
    syncCutoutRimToBorder(p.border);
    syncColorHexInputs();
    syncSliderReadouts();
    pushHistoryNow();
    schedulePreview(70);
  });
});

['b1-text', 'b2-text'].forEach((id) => {
  document.getElementById(id).addEventListener('input', () => {
    pushHistoryDebounced(380);
    schedulePreview(220);
  });
});

['b1-border-color', 'b1-inner-color', 'b1-text-color', 'b2-border-color', 'b2-inner-color', 'b2-text-color', 'cutout-rim-color'].forEach((id) => {
  const el = document.getElementById(id);
  el.addEventListener('input', () => {
    const hexEl = document.querySelector(`.hex-input[data-color-for="${id}"]`);
    if (hexEl) hexEl.value = el.value.toUpperCase();
    if (id === 'b1-border-color') {
      syncCutoutRimToBorder(el.value);
    } else if (id === 'cutout-rim-color') {
      const borderHex = document.getElementById('b1-border-color')?.value || '';
      state.cutout_rim_linked_to_border = (el.value.toLowerCase() === borderHex.toLowerCase());
    }
    pushHistoryDebounced(380);
    schedulePreview(220);
  });
});

document.querySelectorAll('.hex-input').forEach((hexEl) => {
  const colorId = hexEl.dataset.colorFor;
  hexEl.addEventListener('input', () => {
    const norm = normalizeHex(hexEl.value);
    if (!norm) return;
    const colorEl = document.getElementById(colorId);
    if (colorEl && colorEl.value.toLowerCase() !== norm) {
      colorEl.value = norm;
      if (colorId === 'b1-border-color') {
        syncCutoutRimToBorder(norm);
      } else if (colorId === 'cutout-rim-color') {
        const borderHex = document.getElementById('b1-border-color')?.value || '';
        state.cutout_rim_linked_to_border = (norm.toLowerCase() === borderHex.toLowerCase());
      }
      pushHistoryDebounced(320);
      schedulePreview(160);
    }
  });
  const finalize = () => {
    const norm = normalizeHex(hexEl.value);
    const colorEl = document.getElementById(colorId);
    if (norm && colorEl) {
      colorEl.value = norm;
      hexEl.value = norm.toUpperCase();
      if (colorId === 'b1-border-color') {
        syncCutoutRimToBorder(norm);
      } else if (colorId === 'cutout-rim-color') {
        const borderHex = document.getElementById('b1-border-color')?.value || '';
        state.cutout_rim_linked_to_border = (norm.toLowerCase() === borderHex.toLowerCase());
      }
      pushHistoryNow();
      schedulePreview(70);
    } else if (colorEl) {
      hexEl.value = colorEl.value.toUpperCase();
    }
  };
  hexEl.addEventListener('blur', finalize);
  hexEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      finalize();
      hexEl.blur();
    }
  });
});

// Cutout Palette Strip target switcher & renderer
document.querySelectorAll('#palette-target-group .seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#palette-target-group .seg-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.palette_target = btn.dataset.target;
    document.getElementById('eye-target-select').value = state.palette_target;
  });
});

function renderCutoutPalette() {
  const wrap = document.getElementById('cutout-palette-wrap');
  const box = document.getElementById('cutout-palette-swatches');
  if (!wrap || !box) return;
  if (!state.cutout_preview_src && (!state.cutout_palette || !state.cutout_palette.length)) {
    wrap.classList.add('hidden');
    return;
  }
  wrap.classList.remove('hidden');
  box.innerHTML = '';
  for (const hex of (state.cutout_palette || [])) {
    const norm = normalizeHex(hex);
    if (!norm) continue;
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'palette-chip';
    chip.style.background = norm;
    chip.title = `${norm.toUpperCase()} — Click to apply`;
    chip.addEventListener('click', () => {
      applyHexToColorInput(state.palette_target, norm, true);
      setStatus(`Applied ${norm.toUpperCase()}`, 'pill-ok');
    });
    box.appendChild(chip);
  }
}

document.getElementById('sync-colors').addEventListener('change', (e) => {
  state.sync_bubble_colors = e.target.checked;
  syncDynamicVisibility();
  pushHistoryNow();
  schedulePreview(70);
});

wireSegmented('text-style-group', 'textStyle', (val) => {
  state.text_style = val === 'extruded' ? 'extruded' : (val === 'flush' ? 'flush' : 'textured');
});

wireSegmented('atlas-size-group', 'atlasSize', (val) => {
  state.atlas_size = Number(val) === 1024 ? 1024 : 2048;
});

document.querySelectorAll('#thumb-res-group .thumb-res-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.thumb_res = Number(btn.dataset.thumbRes) || 150;
    document.querySelectorAll('#thumb-res-group .thumb-res-btn').forEach((b) => {
      b.classList.toggle('active', b === btn);
    });
    const lbl = document.getElementById('thumb-header-label');
    if (lbl) lbl.textContent = `Local Preview (${state.thumb_res}px)`;
    renderCatalogThumbnail();
  });
});

const copyStudioCamBtn = document.getElementById('btn-copy-studio-cam');
if (copyStudioCamBtn) {
  copyStudioCamBtn.addEventListener('click', async () => {
    const prevTxt = copyStudioCamBtn.textContent;
    try {
      copyStudioCamBtn.textContent = 'Generating...';
      const resp = await fetch('/api/thumbnail-script', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildConfigPayload()),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      await navigator.clipboard.writeText(data.luau_script || '');
      copyStudioCamBtn.textContent = 'Copied Luau!';
      setTimeout(() => { copyStudioCamBtn.textContent = prevTxt; }, 1600);
    } catch (err) {
      copyStudioCamBtn.textContent = 'Copy Failed';
      setTimeout(() => { copyStudioCamBtn.textContent = prevTxt; }, 1600);
    }
  });
}

wireSegmented('layout-mode-group', 'layoutMode', (val) => {
  state.layout_mode = val === 'wide' ? 'wide' : 'thumbnail';
});

function setThumbPreviewVisible(vis) {
  state.show_thumb_preview = Boolean(vis);
  const card = document.getElementById('catalog-thumb-card');
  const btn = document.getElementById('btn-toggle-thumb');
  if (card) card.classList.toggle('hidden', !state.show_thumb_preview);
  if (btn) btn.classList.toggle('active', state.show_thumb_preview);
  if (state.show_thumb_preview) renderCatalogThumbnail();
}

document.getElementById('btn-toggle-thumb').addEventListener('click', () => {
  setThumbPreviewVisible(!state.show_thumb_preview);
});
document.getElementById('btn-close-thumb').addEventListener('click', () => {
  setThumbPreviewVisible(false);
});

document.getElementById('auto-condense-text').addEventListener('change', (e) => {
  state.auto_condense_text = e.target.checked;
  pushHistoryNow();
  schedulePreview(70);
});

sliderMap.forEach(([id, valId, dec]) => {
  const el = document.getElementById(id);
  el.addEventListener('input', () => {
    document.getElementById(valId).textContent = parseFloat(el.value).toFixed(dec);
    if (id === 'cutout-scale' && state.hat_cutout_scale === null) {
      const hs = document.getElementById('hat-cutout-scale');
      if (hs) hs.value = el.value;
    }
    pushHistoryDebounced(320);
    if (id !== 'bg-sensitivity') schedulePreview(140);
  });
});

document.getElementById('hat-cutout-scale').addEventListener('input', (e) => {
  const v = parseFloat(e.target.value);
  state.hat_cutout_scale = v;
  document.getElementById('hat-cutout-scale-val').textContent = v.toFixed(2);
  pushHistoryDebounced(320);
  schedulePreview(140);
});

document.getElementById('btn-reset-hat-scale').addEventListener('click', () => {
  state.hat_cutout_scale = null;
  syncPlacementControlsUi();
  pushHistoryNow();
  schedulePreview(70);
});

document.getElementById('double-gap-y').addEventListener('input', () => {
  syncDynamicVisibility();
  pushHistoryDebounced(320);
  schedulePreview(140);
});

document.getElementById('tail-height-pct').addEventListener('input', () => {
  updateTailRefGuide();
  pushHistoryDebounced(320);
  schedulePreview(140);
});

document.getElementById('btn-reset-text-aspect').addEventListener('click', () => {
  document.getElementById('b1-text-scale-x').value = '1.00';
  document.getElementById('b1-text-scale-y').value = '1.00';
  syncSliderReadouts();
  pushHistoryNow();
  schedulePreview(70);
});

// Bidirectional sync between Bubble X/Y sliders and exact numeric inputs
[['bubble-scale-x', 'bubble-scale-x-num', 'bubble-scale-x-val'], ['bubble-scale-y', 'bubble-scale-y-num', 'bubble-scale-y-val']].forEach(([sId, nId, vId]) => {
  const sEl = document.getElementById(sId);
  const nEl = document.getElementById(nId);
  const vEl = document.getElementById(vId);
  if (!sEl || !nEl || !vEl) return;
  sEl.addEventListener('input', () => {
    nEl.value = parseFloat(sEl.value).toFixed(2);
  });
  const applyNum = (commit) => {
    const raw = parseFloat(nEl.value);
    if (Number.isNaN(raw)) {
      if (commit) nEl.value = parseFloat(sEl.value).toFixed(2);
      return;
    }
    const clamped = Math.min(2.0, Math.max(0.5, raw));
    sEl.value = clamped.toFixed(2);
    vEl.textContent = clamped.toFixed(2);
    if (commit) nEl.value = clamped.toFixed(2);
    if (commit) pushHistoryNow();
    else pushHistoryDebounced(300);
    schedulePreview(commit ? 60 : 160);
  };
  nEl.addEventListener('input', () => applyNum(false));
  nEl.addEventListener('change', () => applyNum(true));
});

document.getElementById('btn-reset-bubble-size').addEventListener('click', () => {
  document.getElementById('bubble-scale-x').value = '1.00';
  document.getElementById('bubble-scale-y').value = '1.00';
  syncSliderReadouts();
  pushHistoryNow();
  schedulePreview(70);
});

document.getElementById('cutout-enabled').addEventListener('change', (e) => {
  state.cutout_enabled = e.target.checked;
  pushHistoryNow();
  schedulePreview(70);
});

// Incremental left/right & up/down nudge controls
function stepSize() {
  return parseFloat(document.getElementById('step-size').value) || 0.1;
}
document.getElementById('nudge-left').addEventListener('click', () => {
  const cur = getActivePlacement();
  setActivePlacement({ offset_x: Math.round((cur.offset_x - stepSize()) * 1000) / 1000 });
  syncDynamicVisibility();
  pushHistoryNow();
  schedulePreview(60);
});
document.getElementById('nudge-right').addEventListener('click', () => {
  const cur = getActivePlacement();
  setActivePlacement({ offset_x: Math.round((cur.offset_x + stepSize()) * 1000) / 1000 });
  syncDynamicVisibility();
  pushHistoryNow();
  schedulePreview(60);
});
document.getElementById('nudge-up').addEventListener('click', () => {
  const cur = getActivePlacement();
  setActivePlacement({ offset_y: Math.round((cur.offset_y + stepSize()) * 1000) / 1000 });
  syncDynamicVisibility();
  pushHistoryNow();
  schedulePreview(60);
});
document.getElementById('nudge-down').addEventListener('click', () => {
  const cur = getActivePlacement();
  setActivePlacement({ offset_y: Math.round((cur.offset_y - stepSize()) * 1000) / 1000 });
  syncDynamicVisibility();
  pushHistoryNow();
  schedulePreview(60);
});
document.getElementById('nudge-reset').addEventListener('click', () => {
  setActivePlacement({ offset_x: 0.0, offset_y: 0.0 });
  syncDynamicVisibility();
  pushHistoryNow();
  schedulePreview(60);
});
document.getElementById('btn-flip-cutout').addEventListener('click', () => {
  const cur = getActivePlacement();
  setActivePlacement({ flip_x: !cur.flip_x });
  syncDynamicVisibility();
  pushHistoryNow();
  schedulePreview(60);
});

// File uploads
document.getElementById('template-upload').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  setStatus('Uploading OBJ…', 'pill-busy');
  const fd = new FormData();
  fd.append('file', file);
  try {
    const res = await fetch('/api/upload-template', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Template upload failed');
    const sel = document.getElementById('template-select');
    const opt = document.createElement('option');
    opt.value = data.template_id;
    opt.textContent = `${data.filename} (${data.triangles} tris)`;
    sel.appendChild(opt);
    sel.value = data.template_id;
    state.template_id = data.template_id;
    pushHistoryNow();
    schedulePreview(60);
  } catch (err) {
    alert(err.message);
    setStatus('Error', 'pill-err');
  }
});

function syncDeleteFontButton() {
  const fontSel = document.getElementById('font-select');
  const delBtn = document.getElementById('btn-delete-font');
  if (!fontSel || !delBtn) return;
  const opt = fontSel.options[fontSel.selectedIndex];
  const isUploaded = opt?.dataset?.source === 'uploaded';
  delBtn.classList.toggle('hidden', !isUploaded);
}

document.getElementById('font-select').addEventListener('change', syncDeleteFontButton);

document.getElementById('btn-delete-font').addEventListener('click', async () => {
  const fontSel = document.getElementById('font-select');
  const opt = fontSel.options[fontSel.selectedIndex];
  if (!opt || opt.dataset.source !== 'uploaded') return;
  const fontId = opt.value;
  try {
    const res = await fetch(`/api/fonts/${encodeURIComponent(fontId)}`, { method: 'DELETE' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Could not remove font');
    opt.remove();
    if (fontSel.options.length > 0) fontSel.selectedIndex = 0;
    syncDeleteFontButton();
    pushHistoryNow();
    schedulePreview(60);
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById('font-upload').addEventListener('change', async (e) => {
  const files = Array.from(e.target.files || []);
  e.target.value = '';
  if (!files.length) return;
  const sel = document.getElementById('font-select');
  let lastId = null;
  for (const file of files) {
    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await fetch('/api/upload-font', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(`${file.name}: ${data.detail || 'Font upload failed'}`);
      const opt = document.createElement('option');
      opt.value = data.font_id;
      opt.textContent = data.name;
      opt.dataset.source = data.source || 'uploaded';
      sel.prepend(opt);
      lastId = data.font_id;
    } catch (err) {
      alert(err.message);
    }
  }
  if (lastId) {
    sel.value = lastId;
    syncDeleteFontButton();
    pushHistoryNow();
    schedulePreview(60);
  }
});

document.getElementById('cutout-upload').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  setStatus('Removing BG…', 'pill-busy');
  const fd = new FormData();
  fd.append('file', file);
  fd.append('mode', document.getElementById('bg-mode').value);
  fd.append('sensitivity', document.getElementById('bg-sensitivity').value);
  try {
    const res = await fetch('/api/upload-cutout', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Cutout upload failed');
    state.cutout_id = data.cutout_id;
    state.cutout_crop = null;
    state.cutout_enabled = true;
    state.cutout_palette = data.palette || [];
    state.cutout_preview_src = `data:image/png;base64,${data.preview_png_base64}`;
    document.getElementById('cutout-enabled').checked = true;
    document.getElementById('cutout-thumb').src = state.cutout_preview_src;
    document.getElementById('cutout-engine-badge').textContent = data.engine;
    document.getElementById('cutout-preview-box').classList.remove('hidden');
    renderCutoutPalette();
    pushHistoryNow();
    schedulePreview(60);
  } catch (err) {
    alert(err.message);
    setStatus('Error', 'pill-err');
  }
});

document.getElementById('btn-reprocess-cutout').addEventListener('click', async () => {
  if (!state.cutout_id) return;
  setStatus('Reprocessing…', 'pill-busy');
  try {
    const res = await fetch('/api/reprocess-cutout', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cutout_id: state.cutout_id,
        mode: document.getElementById('bg-mode').value,
        sensitivity: parseFloat(document.getElementById('bg-sensitivity').value),
        crop: state.cutout_crop,
        crop_only: false,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Reprocess failed');
    state.cutout_palette = data.palette || [];
    state.cutout_preview_src = `data:image/png;base64,${data.preview_png_base64}`;
    document.getElementById('cutout-thumb').src = state.cutout_preview_src;
    document.getElementById('cutout-engine-badge').textContent = data.engine;
    renderCutoutPalette();
    schedulePreview(60);
  } catch (err) {
    alert(err.message);
  }
});

// Interactive Visual Cutout Cropper Modal
const cropModal = document.getElementById('crop-modal');
const cropCanvas = document.getElementById('crop-canvas');
const cropCtx = cropCanvas.getContext('2d');
const cropReadout = document.getElementById('crop-readout');
let cropImg = null;
let cropRect = [0, 0, 1, 1]; // normalized [x0, y0, x1, y1]
let cropDrag = null; // { mode: 'move'|'nw'|'ne'|'sw'|'se'|'new', startX, startY, origRect }

function drawCropCanvas() {
  if (!cropImg) return;
  const cw = cropCanvas.width;
  const ch = cropCanvas.height;
  cropCtx.clearRect(0, 0, cw, ch);
  cropCtx.drawImage(cropImg, 0, 0, cw, ch);

  const [x0, y0, x1, y1] = cropRect;
  const rx = x0 * cw;
  const ry = y0 * ch;
  const rw = (x1 - x0) * cw;
  const rh = (y1 - y0) * ch;

  // Dim outside region
  cropCtx.fillStyle = 'rgba(2, 6, 23, 0.62)';
  cropCtx.fillRect(0, 0, cw, ry);
  cropCtx.fillRect(0, ry + rh, cw, ch - (ry + rh));
  cropCtx.fillRect(0, ry, rx, rh);
  cropCtx.fillRect(rx + rw, ry, cw - (rx + rw), rh);

  // Crisp selection frame
  cropCtx.strokeStyle = '#e56424';
  cropCtx.lineWidth = 2;
  cropCtx.strokeRect(rx, ry, rw, rh);

  // 4 draggable corner handles
  const hs = 9;
  const corners = [
    [rx, ry],
    [rx + rw, ry],
    [rx, ry + rh],
    [rx + rw, ry + rh],
  ];
  cropCtx.fillStyle = '#e56424';
  for (const [hx, hy] of corners) {
    cropCtx.fillRect(hx - hs / 2, hy - hs / 2, hs, hs);
  }

  cropReadout.textContent =
    `Crop: ${Math.round((x1 - x0) * 100)}% × ${Math.round((y1 - y0) * 100)}%` +
    ` (${Math.round((x1 - x0) * cropImg.naturalWidth)} × ${Math.round((y1 - y0) * cropImg.naturalHeight)} px)`;
}

function getCanvasNormPos(e) {
  const rect = cropCanvas.getBoundingClientRect();
  const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
  const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
  return [nx, ny];
}

function hitTestCropHandle(nx, ny) {
  const [x0, y0, x1, y1] = cropRect;
  const tol = 0.045;
  if (Math.hypot(nx - x0, ny - y0) < tol) return 'nw';
  if (Math.hypot(nx - x1, ny - y0) < tol) return 'ne';
  if (Math.hypot(nx - x0, ny - y1) < tol) return 'sw';
  if (Math.hypot(nx - x1, ny - y1) < tol) return 'se';
  if (nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1) return 'move';
  return 'new';
}

cropCanvas.addEventListener('pointerdown', (e) => {
  if (!cropImg) return;
  cropCanvas.setPointerCapture(e.pointerId);
  const [nx, ny] = getCanvasNormPos(e);
  const mode = hitTestCropHandle(nx, ny);
  cropDrag = { mode, startX: nx, startY: ny, origRect: [...cropRect] };
  if (mode === 'new') {
    cropRect = [nx, ny, Math.min(1, nx + 0.02), Math.min(1, ny + 0.02)];
    drawCropCanvas();
  }
});

cropCanvas.addEventListener('pointermove', (e) => {
  if (!cropDrag || !cropImg) return;
  const [nx, ny] = getCanvasNormPos(e);
  const dx = nx - cropDrag.startX;
  const dy = ny - cropDrag.startY;
  let [x0, y0, x1, y1] = cropDrag.origRect;
  const minSz = 0.05;

  if (cropDrag.mode === 'move') {
    const w = x1 - x0;
    const h = y1 - y0;
    x0 = Math.min(1 - w, Math.max(0, x0 + dx));
    y0 = Math.min(1 - h, Math.max(0, y0 + dy));
    x1 = x0 + w;
    y1 = y0 + h;
  } else if (cropDrag.mode === 'nw') {
    x0 = Math.min(x1 - minSz, Math.max(0, nx));
    y0 = Math.min(y1 - minSz, Math.max(0, ny));
  } else if (cropDrag.mode === 'ne') {
    x1 = Math.max(x0 + minSz, Math.min(1, nx));
    y0 = Math.min(y1 - minSz, Math.max(0, ny));
  } else if (cropDrag.mode === 'sw') {
    x0 = Math.min(x1 - minSz, Math.max(0, nx));
    y1 = Math.max(y0 + minSz, Math.min(1, ny));
  } else if (cropDrag.mode === 'se') {
    x1 = Math.max(x0 + minSz, Math.min(1, nx));
    y1 = Math.max(y0 + minSz, Math.min(1, ny));
  } else if (cropDrag.mode === 'new') {
    x0 = Math.min(cropDrag.startX, nx);
    y0 = Math.min(cropDrag.startY, ny);
    x1 = Math.max(cropDrag.startX, nx);
    y1 = Math.max(cropDrag.startY, ny);
    if (x1 - x0 < minSz) x1 = Math.min(1, x0 + minSz);
    if (y1 - y0 < minSz) y1 = Math.min(1, y0 + minSz);
  }
  cropRect = [x0, y0, x1, y1];
  drawCropCanvas();
});

cropCanvas.addEventListener('pointerup', () => {
  cropDrag = null;
});

function closeCropModal() {
  cropModal.classList.add('hidden');
}

document.getElementById('btn-open-crop').addEventListener('click', () => {
  if (!state.cutout_id) return;
  const img = new Image();
  img.onload = () => {
    cropImg = img;
    const maxW = 580;
    const maxH = 440;
    const scale = Math.min(1, maxW / img.naturalWidth, maxH / img.naturalHeight);
    cropCanvas.width = Math.max(120, Math.round(img.naturalWidth * scale));
    cropCanvas.height = Math.max(120, Math.round(img.naturalHeight * scale));
    cropRect = state.cutout_crop ? [...state.cutout_crop] : [0, 0, 1, 1];
    cropModal.classList.remove('hidden');
    drawCropCanvas();
  };
  img.onerror = () => alert('Could not load original cutout image for cropping.');
  img.src = `/api/cutout-original/${state.cutout_id}?t=${Date.now()}`;
});

document.getElementById('btn-crop-reset').addEventListener('click', () => {
  cropRect = [0, 0, 1, 1];
  drawCropCanvas();
});
document.getElementById('btn-crop-cancel').addEventListener('click', closeCropModal);
document.getElementById('btn-crop-close').addEventListener('click', closeCropModal);

document.getElementById('btn-crop-apply').addEventListener('click', async () => {
  if (!state.cutout_id) return;
  const isFull = cropRect[0] <= 0.005 && cropRect[1] <= 0.005 && cropRect[2] >= 0.995 && cropRect[3] >= 0.995;
  state.cutout_crop = isFull ? null : cropRect.map((v) => Number(v.toFixed(4)));
  closeCropModal();
  setStatus('Cropping cutout…', 'pill-busy');
  try {
    const res = await fetch('/api/reprocess-cutout', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cutout_id: state.cutout_id,
        mode: document.getElementById('bg-mode').value,
        sensitivity: parseFloat(document.getElementById('bg-sensitivity').value),
        crop: state.cutout_crop,
        crop_only: true,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Crop failed');
    state.cutout_palette = data.palette || [];
    state.cutout_preview_src = `data:image/png;base64,${data.preview_png_base64}`;
    document.getElementById('cutout-thumb').src = state.cutout_preview_src;
    document.getElementById('cutout-engine-badge').textContent = data.engine;
    renderCutoutPalette();
    pushHistoryNow();
    schedulePreview(60);
  } catch (err) {
    alert(err.message);
    setStatus('Error', 'pill-err');
  }
});

// Unlit Pixel-Exact Cutout Eyedropper Modal
const eyeModal = document.getElementById('eyedropper-modal');
const eyeCanvas = document.getElementById('eye-canvas');
const eyeCtx = eyeCanvas.getContext('2d');
const eyeTargetSelect = document.getElementById('eye-target-select');
const eyeSwatch = document.getElementById('eye-swatch');
const eyeHex = document.getElementById('eye-hex');
const eyeRgb = document.getElementById('eye-rgb');
let eyeOffscreenData = null; // raw full-res RGBA ImageData from unlit cutout PNG

function closeEyeModal() {
  eyeModal.classList.add('hidden');
}

function openEyeModal() {
  if (!state.cutout_preview_src) return;
  eyeTargetSelect.value = state.palette_target || 'b1-inner-color';
  const img = new Image();
  img.onload = () => {
    // Store exact unscaled raw sRGB pixel data in offscreen canvas
    const off = document.createElement('canvas');
    off.width = img.naturalWidth;
    off.height = img.naturalHeight;
    const octx = off.getContext('2d');
    octx.drawImage(img, 0, 0);
    eyeOffscreenData = octx.getImageData(0, 0, off.width, off.height);

    // Display scaled nicely inside modal
    const maxW = 540;
    const maxH = 420;
    const scale = Math.min(4, Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight));
    eyeCanvas.width = Math.max(120, Math.round(img.naturalWidth * scale));
    eyeCanvas.height = Math.max(120, Math.round(img.naturalHeight * scale));
    eyeCtx.imageSmoothingEnabled = false;
    eyeCtx.clearRect(0, 0, eyeCanvas.width, eyeCanvas.height);
    eyeCtx.drawImage(img, 0, 0, eyeCanvas.width, eyeCanvas.height);

    eyeSwatch.style.background = 'transparent';
    eyeHex.textContent = '#------';
    eyeRgb.textContent = 'RGB(—, —, —)';
    eyeModal.classList.remove('hidden');
  };
  img.src = state.cutout_preview_src;
}

function sampleEyePixel(e) {
  if (!eyeOffscreenData) return null;
  const rect = eyeCanvas.getBoundingClientRect();
  const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
  const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
  const px = Math.min(eyeOffscreenData.width - 1, Math.floor(nx * eyeOffscreenData.width));
  const py = Math.min(eyeOffscreenData.height - 1, Math.floor(ny * eyeOffscreenData.height));
  const idx = (py * eyeOffscreenData.width + px) * 4;
  const d = eyeOffscreenData.data;
  const r = d[idx], g = d[idx + 1], b = d[idx + 2], a = d[idx + 3];
  return { r, g, b, a, hex: rgbToHex(r, g, b) };
}

eyeCanvas.addEventListener('pointermove', (e) => {
  const px = sampleEyePixel(e);
  if (!px || px.a < 140) {
    eyeSwatch.style.background = 'transparent';
    eyeHex.textContent = 'TRANSPARENT';
    eyeRgb.textContent = `A=${px ? px.a : 0}`;
    return;
  }
  eyeSwatch.style.background = px.hex;
  eyeHex.textContent = px.hex.toUpperCase();
  eyeRgb.textContent = `RGB(${px.r}, ${px.g}, ${px.b})`;
});

eyeCanvas.addEventListener('click', (e) => {
  const px = sampleEyePixel(e);
  if (!px || px.a < 140) return;
  const targetId = eyeTargetSelect.value || 'b1-inner-color';
  applyHexToColorInput(targetId, px.hex, true);
  setStatus(`Picked ${px.hex.toUpperCase()}`, 'pill-ok');
  closeEyeModal();
});

document.getElementById('btn-open-eyedropper').addEventListener('click', openEyeModal);
document.getElementById('cutout-thumb').addEventListener('click', openEyeModal);
document.getElementById('btn-eye-close').addEventListener('click', closeEyeModal);
eyeModal.addEventListener('click', (e) => {
  if (e.target === eyeModal) closeEyeModal();
});

// Downloads
async function downloadBlobFromPost(url, payload, fallbackName) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Download failed');
  }
  const cd = res.headers.get('Content-Disposition') || '';
  const match = cd.match(/filename="([^"]+)"/);
  const filename = match ? match[1] : fallbackName;
  const blob = await res.blob();
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// Pre-Export Naming & Leveling Modal
const exportModal = document.getElementById('export-modal');
const exportModalTitle = document.getElementById('export-modal-title');
const exportBaseInput = document.getElementById('export-base-name');
const exportFilesPreview = document.getElementById('export-files-preview');
const exportMeshSection = document.getElementById('export-mesh-section');
const exportMeshBaseInput = document.getElementById('export-mesh-base');
const exportMeshHat = document.getElementById('export-mesh-hat');
const exportMeshLeft = document.getElementById('export-mesh-left');
const exportMeshRight = document.getElementById('export-mesh-right');
const exportRowHat = document.getElementById('export-row-hat');
const exportRowLeft = document.getElementById('export-row-left');
const exportRowRight = document.getElementById('export-row-right');
const exportBakeWorld = document.getElementById('export-bake-world');
const exportConfirmBtn = document.getElementById('btn-export-confirm');

let exportModalMode = 'single'; // 'single' | 'all3' | 'batch'
let exportManualMesh = { hat: false, left_shoulder: false, right_shoulder: false };

function slugifyExportName(raw) {
  const cleaned = (raw || '').trim().replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').toLowerCase();
  return cleaned.slice(0, 40) || 'accessory';
}

function getBatchPayloadItems() {
  const items = state.batchQueue.map((x) => ({ name: x.name, config: x.config }));
  const bulkRaw = document.getElementById('bulk-texts').value.trim();
  if (bulkRaw) {
    const baseCfg = buildConfigPayload();
    for (const line of bulkRaw.split('\n')) {
      const cleaned = line.trim();
      if (!cleaned) continue;
      const cfg = structuredClone(baseCfg);
      if (cleaned.includes('|')) {
        const [t1, t2] = cleaned.split('|', 2).map((s) => s.trim());
        cfg.double_bubble = true;
        cfg.bubble_1.text = t1 || ' ';
        cfg.bubble_2.text = t2 || ' ';
      } else {
        cfg.bubble_1.text = cleaned;
      }
      items.push({ name: cleaned, config: cfg });
    }
  }
  return items;
}

function syncExportMeshDefaults() {
  const baseLabel = (exportMeshBaseInput.value || '').trim() || 'Accessory';
  if (!exportManualMesh.hat) exportMeshHat.value = `${baseLabel} [HAT]`;
  if (!exportManualMesh.left_shoulder) exportMeshLeft.value = `${baseLabel} [LEFT SHOULDER]`;
  if (!exportManualMesh.right_shoulder) exportMeshRight.value = `${baseLabel} [RIGHT SHOULDER]`;
}

function getActiveExportSlots() {
  if (exportModalMode === 'single') return [state.focusedSlot];
  if (exportModalMode === 'all3') return ['left_shoulder', 'right_shoulder', 'hat'];
  return Array.from(document.querySelectorAll('.batch-slot:checked')).map((cb) => cb.value);
}

function updateExportPreview() {
  const slug = slugifyExportName(exportBaseInput.value);
  const slots = getActiveExportSlots();
  if (exportModalMode === 'single') {
    const s = slots[0];
    const stem = `${slug}_${s}`;
    exportFilesPreview.textContent = `${stem}.zip\n├── ${stem}.obj\n├── ${stem}.mtl\n├── ${stem}.png\n└── metadata.json`;
    return;
  }
  if (exportModalMode === 'batch') {
    const batchItems = getBatchPayloadItems();
    const isSingleBatchItem = batchItems.length <= 1;
    if (!isSingleBatchItem) {
      exportFilesPreview.textContent =
        `${slug}.zip (${batchItems.length} items × ${slots.length} slots, flat — no subfolders)\n` +
        slots.map((s) => `├── <item>_${s}.obj / .mtl / .png`).join('\n') +
        `\n└── manifest.json`;
      return;
    }
  }
  const lines = [`${slug}.zip`];
  slots.forEach((s) => {
    const stem = `${slug}_${s}`;
    lines.push(`├── ${stem}.obj / ${stem}.mtl / ${stem}.png`);
  });
  lines.push('└── manifest.json');
  exportFilesPreview.textContent = lines.join('\n');
}

function openExportModal(mode) {
  exportModalMode = mode;
  exportManualMesh = { hat: false, left_shoulder: false, right_shoulder: false };

  const cfg = buildConfigPayload(state.focusedSlot);
  const rawText = (cfg.bubble_1.text || '').replace(/[\r\n]+/g, ' ').trim();
  const defaultDisplay = rawText.slice(0, 32) || 'Accessory';
  const defaultSlug = slugifyExportName(rawText || 'accessory');

  if (mode === 'single') {
    const slotTitle = {
      hat: 'Hat',
      left_shoulder: 'Left Shoulder (Character Left)',
      right_shoulder: 'Right Shoulder (Character Right)',
    }[state.focusedSlot] || state.focusedSlot;
    exportModalTitle.textContent = `Export Focused Slot — ${slotTitle}`;
    exportBaseInput.value = defaultSlug;
    exportMeshBaseInput.value = defaultDisplay;
    exportMeshSection.classList.remove('hidden');
    exportRowHat.classList.toggle('hidden', state.focusedSlot !== 'hat');
    exportRowLeft.classList.toggle('hidden', state.focusedSlot !== 'left_shoulder');
    exportRowRight.classList.toggle('hidden', state.focusedSlot !== 'right_shoulder');
    exportConfirmBtn.textContent = 'Export ZIP';
  } else if (mode === 'all3') {
    exportModalTitle.textContent = 'Export All 3 Slots (Flat ZIP)';
    exportBaseInput.value = defaultSlug;
    exportMeshBaseInput.value = defaultDisplay;
    exportMeshSection.classList.remove('hidden');
    exportRowHat.classList.remove('hidden');
    exportRowLeft.classList.remove('hidden');
    exportRowRight.classList.remove('hidden');
    exportConfirmBtn.textContent = 'Export All 3 (.zip)';
  } else {
    const slots = getActiveExportSlots();
    if (!slots.length) {
      alert('Select at least one target slot (Hat, Left Shoulder, or Right Shoulder).');
      return;
    }
    const items = getBatchPayloadItems();
    const isSingle = items.length <= 1;
    exportModalTitle.textContent = isSingle
      ? 'Export Batch (Flat ZIP)'
      : `Export Batch — ${items.length} Items × ${slots.length} Slots`;
    exportBaseInput.value = isSingle ? defaultSlug : 'roblox_ugc_batch';
    exportMeshBaseInput.value = defaultDisplay;
    exportMeshSection.classList.toggle('hidden', !isSingle);
    exportRowHat.classList.toggle('hidden', !slots.includes('hat'));
    exportRowLeft.classList.toggle('hidden', !slots.includes('left_shoulder'));
    exportRowRight.classList.toggle('hidden', !slots.includes('right_shoulder'));
    exportConfirmBtn.textContent = 'Download Batch (.zip)';
  }

  syncExportMeshDefaults();
  updateExportPreview();
  exportModal.classList.remove('hidden');
  setTimeout(() => {
    exportBaseInput.focus();
    exportBaseInput.select();
  }, 20);
}

function closeExportModal() {
  exportModal.classList.add('hidden');
}

exportBaseInput.addEventListener('input', updateExportPreview);
exportMeshBaseInput.addEventListener('input', syncExportMeshDefaults);
exportMeshHat.addEventListener('input', () => { exportManualMesh.hat = true; });
exportMeshLeft.addEventListener('input', () => { exportManualMesh.left_shoulder = true; });
exportMeshRight.addEventListener('input', () => { exportManualMesh.right_shoulder = true; });
document.getElementById('btn-export-close').addEventListener('click', closeExportModal);
document.getElementById('btn-export-cancel').addEventListener('click', closeExportModal);
exportModal.addEventListener('click', (e) => {
  if (e.target === exportModal) closeExportModal();
});

exportModal.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && e.target.tagName === 'INPUT' && e.target.type !== 'checkbox') {
    e.preventDefault();
    exportConfirmBtn.click();
  } else if (e.key === 'Escape') {
    closeExportModal();
  }
});

// Legal, Privacy & Third-Party Notices Modal
const legalModal = document.getElementById('legal-modal');
function openLegalModal() {
  legalModal?.classList.remove('hidden');
}
function closeLegalModal() {
  legalModal?.classList.add('hidden');
}
document.getElementById('btn-open-legal')?.addEventListener('click', openLegalModal);
document.getElementById('btn-legal-close')?.addEventListener('click', closeLegalModal);
document.getElementById('btn-legal-ok')?.addEventListener('click', closeLegalModal);
legalModal?.addEventListener('click', (e) => {
  if (e.target === legalModal) closeLegalModal();
});
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && legalModal && !legalModal.classList.contains('hidden')) {
    closeLegalModal();
  }
});

async function executeExportFromModal() {
  const baseName = (exportBaseInput.value || '').trim() || 'accessory';
  const bakeWorld = exportBakeWorld.checked;
  const meshNames = {
    hat: (exportMeshHat.value || '').trim(),
    left_shoulder: (exportMeshLeft.value || '').trim(),
    right_shoulder: (exportMeshRight.value || '').trim(),
  };

  closeExportModal();

  if (exportModalMode === 'single') {
    setStatus('Exporting ZIP…', 'pill-busy');
    const cfg = buildConfigPayload(state.focusedSlot);
    if (state.auto_mirror_shoulder_tail) {
      if (cfg.slot === 'left_shoulder') cfg.tail_side = 'left';
      else if (cfg.slot === 'right_shoulder') cfg.tail_side = 'right';
    }
    cfg.export_name = baseName;
    cfg.mesh_name = meshNames[cfg.slot] || `${baseName} [${cfg.slot.toUpperCase()}]`;
    cfg.bake_world_position = bakeWorld;
    try {
      await downloadBlobFromPost('/api/export', cfg, `${slugifyExportName(baseName)}_${cfg.slot}.zip`);
      setStatus(bakeWorld ? 'Exported (leveled) ✓' : 'Exported (0,0,0) ✓', 'pill-ok');
    } catch (err) {
      alert(err.message);
      setStatus('Error', 'pill-err');
    }
    return;
  }

  if (exportModalMode === 'all3') {
    setStatus('Exporting All 3…', 'pill-busy');
    const cfg = buildConfigPayload();
    try {
      await downloadBlobFromPost(
        '/api/export-batch',
        {
          items: [{ name: baseName, config: cfg }],
          slots: ['left_shoulder', 'right_shoulder', 'hat'],
          auto_mirror_shoulder_tail: state.auto_mirror_shoulder_tail,
          export_name: baseName,
          mesh_names: meshNames,
          bake_world_position: bakeWorld,
        },
        `${slugifyExportName(baseName)}.zip`
      );
      setStatus('Exported All 3 ✓', 'pill-ok');
    } catch (err) {
      alert(err.message);
      setStatus('Error', 'pill-err');
    }
    return;
  }

  // Batch export
  const slots = Array.from(document.querySelectorAll('.batch-slot:checked')).map((cb) => cb.value);
  if (!slots.length) {
    alert('Select at least one target slot (Hat, Left Shoulder, or Right Shoulder).');
    return;
  }
  const items = getBatchPayloadItems();
  if (!items.length) {
    const cfg = buildConfigPayload();
    items.push({ name: baseName, config: cfg });
  }
  setStatus('Batch Exporting…', 'pill-busy');
  try {
    await downloadBlobFromPost(
      '/api/export-batch',
      {
        items,
        slots,
        auto_mirror_shoulder_tail: state.auto_mirror_shoulder_tail,
        export_name: baseName,
        mesh_names: items.length === 1 ? meshNames : null,
        bake_world_position: bakeWorld,
      },
      `${slugifyExportName(baseName)}.zip`
    );
    setStatus(`Exported ${items.length * slots.length} items ✓`, 'pill-ok');
  } catch (err) {
    alert(err.message);
    setStatus('Error', 'pill-err');
  }
}

exportConfirmBtn.addEventListener('click', executeExportFromModal);

document.getElementById('btn-export-single').addEventListener('click', () => openExportModal('single'));
document.getElementById('btn-export-all-top').addEventListener('click', () => openExportModal('all3'));

// Batch Queue
function renderBatchQueue() {
  const ul = document.getElementById('batch-queue-list');
  ul.innerHTML = '';
  state.batchQueue.forEach((item, idx) => {
    const li = document.createElement('li');
    const lbl = document.createElement('span');
    lbl.textContent =
      `${idx + 1}. ${item.name}` +
      (item.config.double_bubble ? ' [2x]' : '') +
      (item.config.cutout.enabled ? ' [IMG]' : '');
    const rm = document.createElement('button');
    rm.textContent = '×';
    rm.addEventListener('click', () => {
      state.batchQueue.splice(idx, 1);
      renderBatchQueue();
    });
    li.appendChild(lbl);
    li.appendChild(rm);
    ul.appendChild(li);
  });
}

document.getElementById('btn-add-batch').addEventListener('click', () => {
  const cfg = buildConfigPayload();
  const label = cfg.double_bubble ? `${cfg.bubble_1.text} | ${cfg.bubble_2.text}` : cfg.bubble_1.text;
  state.batchQueue.push({ name: label.trim() || `Item ${state.batchQueue.length + 1}`, config: cfg });
  renderBatchQueue();
});

document.getElementById('btn-clear-batch').addEventListener('click', () => {
  state.batchQueue = [];
  renderBatchQueue();
});

document.getElementById('btn-export-batch').addEventListener('click', () => openExportModal('batch'));

loadInitialConfig();

// Progressive Web App (PWA) Service Worker registration & install button
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(() => {});
  });
}

let deferredInstallPrompt = null;
const installBtn = document.getElementById('btn-install-pwa');

window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  deferredInstallPrompt = e;
  if (installBtn && !window.matchMedia('(display-mode: standalone)').matches) {
    installBtn.classList.remove('hidden');
  }
});

if (installBtn) {
  installBtn.addEventListener('click', async () => {
    if (!deferredInstallPrompt) return;
    deferredInstallPrompt.prompt();
    try {
      await deferredInstallPrompt.userChoice;
    } catch (_) {}
    deferredInstallPrompt = null;
    installBtn.classList.add('hidden');
  });
}

window.addEventListener('appinstalled', () => {
  deferredInstallPrompt = null;
  if (installBtn) installBtn.classList.add('hidden');
});
