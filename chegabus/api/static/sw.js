const SHELL = "chegabus-shell-v1", FILES = ["./", "index.html", "style.css", "app.js", "icon.svg"];
self.addEventListener("install", e => e.waitUntil(caches.open(SHELL).then(c => c.addAll(FILES))));
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.pathname.startsWith("/paradas") || u.pathname.startsWith("/feedback")) return; // dados sempre da rede
  e.respondWith(caches.match(e.request).then(r => r || fetch(e.request)));
});
