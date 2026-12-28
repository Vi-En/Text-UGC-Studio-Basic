const CACHE_NAME = 'text-ugc-studio-v1.0.1';

const APP_SHELL = [
  '/',
  '/manifest.webmanifest',
  '/static/style.css',
  '/static/app.js',
  '/static/r6_avatar.js',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png',
  '/static/icons/icon-maskable-512.png',
  '/static/assets/BlockyCharacter.fbx',
  '/static/assets/TXT_StevieStandard_ALB.png',
  '/static/vendor/three/build/three.module.js',
  '/static/vendor/three/examples/jsm/controls/OrbitControls.js',
  '/static/vendor/three/examples/jsm/loaders/GLTFLoader.js',
  '/static/vendor/three/examples/jsm/loaders/FBXLoader.js',
  '/static/vendor/three/examples/jsm/utils/BufferGeometryUtils.js',
  '/static/vendor/three/examples/jsm/libs/fflate.module.js',
  '/static/vendor/three/examples/jsm/curves/NURBSCurve.js',
  '/static/vendor/three/examples/jsm/curves/NURBSUtils.js',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).catch(() => undefined)
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/api/')) return;

  // Network-first with cache fallback so updates arrive immediately while offline shell still loads.
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res && res.status === 200) {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone)).catch(() => undefined);
        }
        return res;
      })
      .catch(() =>
        caches.match(req).then((cached) => {
          if (cached) return cached;
          if (req.mode === 'navigate') return caches.match('/');
          return new Response('Offline', { status: 503, statusText: 'Offline' });
        })
      )
  );
});
