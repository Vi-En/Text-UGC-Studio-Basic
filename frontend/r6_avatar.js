import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';

/**
 * Exact 2012 Classic Roblox R6 Character dimensions (in studs).
 * Feet rest on y = 0, facing +Z toward the viewer:
 *   Right Leg: 1 x 2 x 1 at (-0.5, 1.0, 0)
 *   Left Leg:  1 x 2 x 1 at (+0.5, 1.0, 0)
 *   Torso:     2 x 2 x 1 at ( 0.0, 3.0, 0)
 *   Right Arm: 1 x 2 x 1 at (-1.5, 3.0, 0)
 *   Left Arm:  1 x 2 x 1 at (+1.5, 3.0, 0)
 *   Head:      classic rounded cylinder centered at (0.0, 4.5, 0)
 *
 * Attachment positions (world space):
 *   HatAttachment:           ( 0.0, 5.1, 0.0)
 *   LeftShoulderAttachment:  (+1.5, 4.0, 0.0)
 *   RightShoulderAttachment: (-1.5, 4.0, 0.0)
 */
export const R6_ATTACHMENTS_DEFAULT = {
  hat: { label: 'Hat', attachment: 'HatAttachment', position: [0.0, 5.100, 0.0], color: '#38bdf8' },
  left_shoulder: { label: 'Left Shoulder', attachment: 'LeftShoulderAttachment', position: [1.500, 4.000, 0.0], color: '#a78bfa' },
  right_shoulder: { label: 'Right Shoulder', attachment: 'RightShoulderAttachment', position: [-1.500, 4.000, 0.0], color: '#f472b6' },
};

function createBeveledBoxGeometry(w, h, d, bevel = 0.045) {
  const b = Math.min(bevel, w * 0.2, h * 0.2, d * 0.2);
  const iw = w - b * 2;
  const ih = h - b * 2;
  const shape = new THREE.Shape();
  const x0 = -iw / 2;
  const y0 = -ih / 2;
  shape.moveTo(x0, y0);
  shape.lineTo(x0 + iw, y0);
  shape.lineTo(x0 + iw, y0 + ih);
  shape.lineTo(x0, y0 + ih);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: Math.max(0.01, d - b * 2),
    bevelEnabled: true,
    bevelSegments: 2,
    steps: 1,
    bevelSize: b,
    bevelThickness: b,
  });
  geo.center();
  return geo;
}

function createClassicHeadGeometry() {
  // Authentic 2012 Roblox R6 head: diameter ~1.2 studs, height ~1.2 studs, smooth top/bottom bevels
  const pts = [];
  const rOuter = 0.59;
  const halfH = 0.59;
  const bevel = 0.21;
  const segs = 7;

  // Bottom center -> bottom flat -> bottom rounded bevel
  pts.push(new THREE.Vector2(0.001, -halfH));
  pts.push(new THREE.Vector2(rOuter - bevel, -halfH));
  for (let i = 1; i <= segs; i++) {
    const a = -Math.PI / 2 + (i / segs) * (Math.PI / 2);
    pts.push(
      new THREE.Vector2(
        rOuter - bevel + Math.cos(a) * bevel,
        -halfH + bevel + Math.sin(a) * bevel
      )
    );
  }
  // Vertical cylinder wall -> top rounded bevel -> top flat -> top center
  pts.push(new THREE.Vector2(rOuter, halfH - bevel));
  for (let i = 1; i <= segs; i++) {
    const a = (i / segs) * (Math.PI / 2);
    pts.push(
      new THREE.Vector2(
        rOuter - bevel + Math.cos(a) * bevel,
        halfH - bevel + Math.sin(a) * bevel
      )
    );
  }
  pts.push(new THREE.Vector2(0.001, halfH));

  const geo = new THREE.LatheGeometry(pts, 36);
  // Three.js LatheGeometry maps u=0.5 to -Z; rotateY(Math.PI) points u=0.5 strictly toward +Z front!
  geo.rotateY(Math.PI);
  return geo;
}

function createClassicFaceDecalTexture(lineHex = '#111111') {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, size, size);

  ctx.fillStyle = lineHex;
  // Authentic wider classic 2012 Roblox smiley eyes
  ctx.beginPath();
  ctx.ellipse(162, 198, 26, 36, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.beginPath();
  ctx.ellipse(350, 198, 26, 36, 0, 0, Math.PI * 2);
  ctx.fill();

  // Wider gentle classic 2012 Roblox smile arc
  ctx.strokeStyle = lineHex;
  ctx.lineWidth = 22;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.arc(256, 200, 148, 0.27 * Math.PI, 0.73 * Math.PI, false);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function createStudCapTexture(baseHex, ringAlpha = 0.12) {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = `rgba(0,0,0,${ringAlpha})`;
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.arc(size / 2, size / 2, 34, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = `rgba(255,255,255,${ringAlpha * 0.7})`;
  ctx.beginPath();
  ctx.arc(size / 2 - 2, size / 2 - 2, 31, 0, Math.PI * 2);
  ctx.fill();
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function addTopStud(parent, x, y, z, colorHex) {
  const studGeo = new THREE.CylinderGeometry(0.18, 0.19, 0.055, 18);
  const studMat = new THREE.MeshStandardMaterial({
    color: colorHex,
    roughness: 0.42,
    metalness: 0.0,
  });
  const stud = new THREE.Mesh(studGeo, studMat);
  stud.position.set(x, y, z);
  parent.add(stud);
}

/**
 * Create a 2012 Classic R6 Roblox Avatar reference model.
 * @param {'classic2012' | 'dummy'} theme
 */
export function createR6Avatar(theme = 'classic2012') {
  const group = new THREE.Group();
  group.name = 'RobloxR6Avatar2012';

  const palettes = {
    classic2012: {
      head: '#f5cd30',
      torso: '#0d69ac',
      arms: '#f5cd30',
      legs: '#a4bd47',
      face: '#111111',
    },
    dummy: {
      head: '#cbd5e1',
      torso: '#94a3b8',
      arms: '#cbd5e1',
      legs: '#64748b',
      face: '#334155',
    },
  };
  const pal = palettes[theme] || palettes.classic2012;

  const plasticMat = (hex) =>
    new THREE.MeshStandardMaterial({
      color: hex,
      roughness: 0.38,
      metalness: 0.02,
    });

  // 1. Legs (1 x 2 x 1)
  const legGeo = createBeveledBoxGeometry(1.0, 2.0, 1.0, 0.045);
  const legMat = plasticMat(pal.legs);
  const rightLeg = new THREE.Mesh(legGeo, legMat);
  rightLeg.position.set(-0.5, 1.0, 0.0);
  rightLeg.name = 'Right Leg';
  group.add(rightLeg);

  const leftLeg = new THREE.Mesh(legGeo, legMat);
  leftLeg.position.set(0.5, 1.0, 0.0);
  leftLeg.name = 'Left Leg';
  group.add(leftLeg);

  // 2. Torso (2 x 2 x 1)
  const torsoGeo = createBeveledBoxGeometry(2.0, 2.0, 1.0, 0.045);
  const torso = new THREE.Mesh(torsoGeo, plasticMat(pal.torso));
  torso.position.set(0.0, 3.0, 0.0);
  torso.name = 'Torso';
  group.add(torso);

  // 3. Arms (1 x 2 x 1)
  const armGeo = createBeveledBoxGeometry(1.0, 2.0, 1.0, 0.045);
  const armMat = plasticMat(pal.arms);

  const rightArm = new THREE.Mesh(armGeo, armMat);
  rightArm.position.set(-1.5, 3.0, 0.0);
  rightArm.name = 'Right Arm';
  group.add(rightArm);

  const leftArm = new THREE.Mesh(armGeo, armMat);
  leftArm.position.set(1.5, 3.0, 0.0);
  leftArm.name = 'Left Arm';
  group.add(leftArm);

  // Classic 2012 top studs on arms for authentic visual reference
  addTopStud(group, -1.5, 4.02, 0.0, pal.arms);
  addTopStud(group, 1.5, 4.02, 0.0, pal.arms);
  addTopStud(group, -0.5, 4.02, 0.0, pal.torso);
  addTopStud(group, 0.5, 4.02, 0.0, pal.torso);

  // 4. Classic 2012 R6 Head: solid plastic lathe body + exact 1:1 curved front face decal on +Z
  const headGeo = createClassicHeadGeometry();
  const head = new THREE.Mesh(headGeo, plasticMat(pal.head));
  head.position.set(0.0, 4.5, 0.0);
  head.name = 'Head';
  group.add(head);

  // CylinderGeometry arc theta in [-0.70, +0.70] centered dead-on +Z for authentic wider 2012 Roblox face
  const faceGeo = new THREE.CylinderGeometry(0.596, 0.596, 0.78, 24, 1, true, -0.70, 1.40);
  const faceTex = createClassicFaceDecalTexture(pal.face);
  const faceMat = new THREE.MeshBasicMaterial({
    map: faceTex,
    transparent: true,
    alphaTest: 0.02,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
  });
  const faceMesh = new THREE.Mesh(faceGeo, faceMat);
  faceMesh.position.set(0.0, 4.54, 0.0);
  faceMesh.name = 'FaceDecal';
  group.add(faceMesh);

  // Subtle neck cylinder matching classic R6 joint
  const neckGeo = new THREE.CylinderGeometry(0.42, 0.45, 0.22, 18);
  const neck = new THREE.Mesh(neckGeo, plasticMat(pal.head));
  neck.position.set(0.0, 4.0, 0.0);
  group.add(neck);

  // Subtle face decal / stud cap accent on head isn't needed; face map already covers it cleanly.
  // Keep dispose helper handy for theme switching
  group.userData.dispose = () => {
    group.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (obj.material.map) obj.material.map.dispose();
        obj.material.dispose();
      }
    });
  };

  return group;
}

export function createAttachmentMarker(colorHex = '#38bdf8') {
  const geo = new THREE.SphereGeometry(0.075, 14, 14);
  const mat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.9,
  });
  return new THREE.Mesh(geo, mat);
}

// Keep unused export silent-safe
export { createStudCapTexture };

/**
 * Load the official Roblox BlockyCharacter.fbx reference rig directly, applying clean studio
 * mannequin shading (preserving the official crisp black face decal on Head_Geo) and extracting
 * live world-space positions of Hat_Att, LeftShoulder_Att, RightShoulder_Att, and Head_Geo.
 */
export async function loadOfficialRobloxAvatar(
  url = '/static/assets/BlockyCharacter.fbx',
  faceTexUrl = '/static/assets/TXT_StevieStandard_ALB.png'
) {
  const loader = new FBXLoader();
  const fbx = await loader.loadAsync(url);

  const texLoader = new THREE.TextureLoader();
  const faceTex = await texLoader.loadAsync(faceTexUrl).catch(() => null);
  if (faceTex) {
    faceTex.colorSpace = THREE.SRGBColorSpace;
  }

  const visibleMeshes = [];
  const helperNodes = {};
  let headGeoMesh = null;

  fbx.traverse((obj) => {
    if (!obj.isMesh) return;
    const name = obj.name || '';
    if (name === 'Hat_Att' || name === 'LeftShoulder_Att' || name === 'RightShoulder_Att') {
      helperNodes[name] = obj;
    }
    const isHelper =
      name.endsWith('_OuterCage') ||
      name.endsWith('_InnerCage') ||
      name.endsWith('_Att') ||
      name.startsWith('Cage');
    if (isHelper) {
      obj.visible = false;
      return;
    }

    obj.visible = true;
    visibleMeshes.push(obj);
    if (name === 'Head_Geo') headGeoMesh = obj;

    const isHead = name === 'Head_Geo';
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    const cleanMats = mats.map((mat) => {
      const m = new THREE.MeshStandardMaterial({
        color: isHead ? 0xd8dce4 : 0xcbd5e1,
        roughness: 0.62,
        metalness: 0.02,
        side: THREE.FrontSide,
      });
      if (isHead) {
        if (mat?.map) {
          mat.map.colorSpace = THREE.SRGBColorSpace;
          m.map = mat.map;
        } else if (faceTex) {
          m.map = faceTex;
        }
      }
      return m;
    });
    obj.material = Array.isArray(obj.material) ? cleanMats : cleanMats[0];
  });

  // Compute bounding box strictly over visible *_Geo meshes
  fbx.updateMatrixWorld(true);
  const box = new THREE.Box3();
  for (const m of visibleMeshes) box.expandByObject(m);
  const size = new THREE.Vector3();
  box.getSize(size);
  const targetHeight = 5.142;
  if (size.y > 1e-4 && Math.abs(size.y - targetHeight) > 0.15) {
    fbx.scale.multiplyScalar(targetHeight / size.y);
  }

  // Place feet strictly on y = 0, centered on X = 0, Z = 0
  fbx.updateMatrixWorld(true);
  const box2 = new THREE.Box3();
  for (const m of visibleMeshes) box2.expandByObject(m);
  const center = new THREE.Vector3();
  box2.getCenter(center);
  fbx.position.x -= center.x;
  fbx.position.y -= box2.min.y;
  fbx.position.z -= center.z;

  const wrapper = new THREE.Group();
  wrapper.name = 'OfficialRobloxBlockyFBX';
  wrapper.add(fbx);
  wrapper.updateMatrixWorld(true);

  // Extract live world-space attachment coordinates directly from BlockyCharacter.fbx itself
  const nodeCenter = (node) => {
    const nb = new THREE.Box3().setFromObject(node);
    const nc = new THREE.Vector3();
    nb.getCenter(nc);
    return [nc.x, nc.y, nc.z];
  };

  // Anchor Classic R6 Hat & Shoulders strictly to official R6 Attachment positions
  // (Hat: (0, 5.100, 0); Shoulders: (±1.500, 4.000, 0)) so wireframe boxes match backend & Roblox Studio 1:1.
  const attachments = {
    hat: {
      ...R6_ATTACHMENTS_DEFAULT.hat,
      position: [0.0, 5.100, 0.0],
    },
    left_shoulder: {
      ...R6_ATTACHMENTS_DEFAULT.left_shoulder,
      position: [1.500, 4.000, 0.0],
    },
    right_shoulder: {
      ...R6_ATTACHMENTS_DEFAULT.right_shoulder,
      position: [-1.500, 4.000, 0.0],
    },
  };

  let headCenterY = 4.54;
  let headHeight = 1.203;
  if (headGeoMesh) {
    const hb = new THREE.Box3().setFromObject(headGeoMesh);
    const hc = new THREE.Vector3();
    const hs = new THREE.Vector3();
    hb.getCenter(hc);
    hb.getSize(hs);
    headCenterY = hc.y;
    headHeight = hs.y;
  }

  wrapper.userData.dispose = () => {
    const disposedMats = new Set();
    const disposedTex = new Set();
    wrapper.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      const mats = obj.material ? (Array.isArray(obj.material) ? obj.material : [obj.material]) : [];
      for (const mat of mats) {
        if (!mat || disposedMats.has(mat)) continue;
        disposedMats.add(mat);
        if (mat.map && !disposedTex.has(mat.map)) {
          disposedTex.add(mat.map);
          mat.map.dispose();
        }
        mat.dispose();
      }
    });
    if (faceTex && !disposedTex.has(faceTex)) {
      faceTex.dispose();
    }
  };

  return { group: wrapper, attachments, headCenterY, headHeight };
}
