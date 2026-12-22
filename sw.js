const CACHE = 'weapon-ai-pro-v9';
const ASSETS = ['./', './index.html', './worker.js', './manifest.webmanifest', './icon-192.png', './icon-512.png', './ort/ort.min.js', './ort/ort-wasm-simd-threaded.wasm', './ort/ort-wasm-simd-threaded.mjs', './model/weapon-detector-small-int8.onnx'];

self.addEventListener('install', event => {
  event.waitUntil(caches.open(CACHE).then(c => c.addAll(ASSETS)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  const req = event.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  const url = new URL(req.url);
  const dynamic = req.mode === 'navigate' || url.pathname.endsWith('/') || /\/(index\.html|worker\.js)$/.test(url.pathname);
  if (dynamic) {
    // Page et moteur : toujours chercher la dernière version, retomber sur le cache hors ligne sinon.
    event.respondWith(
      fetch(req).then(res => {
        if (res && res.ok) { const copy = res.clone(); caches.open(CACHE).then(c => c.put(req, copy)); }
        return res;
      }).catch(() => caches.match(req).then(c => c || caches.match('./index.html')))
    );
  } else {
    // Modèle, moteur d'inférence, icônes : cache d'abord (gros fichiers stables).
    event.respondWith(
      caches.match(req).then(cached => {
        if (cached) return cached;
        return fetch(req).then(res => {
          if (res && res.ok) { const copy = res.clone(); caches.open(CACHE).then(c => c.put(req, copy)); }
          return res;
        });
      })
    );
  }
});
