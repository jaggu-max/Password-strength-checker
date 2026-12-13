"use strict";

var CACHE_NAME = "password-checker-static-v1";
var STATIC_ASSETS = [
  "/static/css/style.css",
  "/static/js/app.js",
  "/static/js/auth.js",
  "/static/js/pwa.js",
  "/static/img/mosaic.svg",
  "/static/img/pwa-icon.svg",
  "/static/manifest.webmanifest",
  "/static/offline.html"
];

self.addEventListener("install", function (event) {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then(function (cache) { return cache.addAll(STATIC_ASSETS); })
      .then(function () { return self.skipWaiting(); })
  );
});

self.addEventListener("activate", function (event) {
  event.waitUntil(
    caches.keys().then(function (keys) {
      return Promise.all(keys.map(function (key) {
        return key.indexOf("password-checker-static-") === 0 && key !== CACHE_NAME
          ? caches.delete(key)
          : Promise.resolve(false);
      }));
    }).then(function () { return self.clients.claim(); })
  );
});

self.addEventListener("fetch", function (event) {
  var request = event.request;
  if (request.method !== "GET" || new URL(request.url).origin !== self.location.origin) {
    return;
  }

  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request).catch(function () {
        return caches.match("/static/offline.html");
      })
    );
    return;
  }

  if (new URL(request.url).pathname.indexOf("/static/") === 0) {
    event.respondWith(
      caches.match(request, { ignoreSearch: true }).then(function (cached) {
        if (cached) return cached;
        return fetch(request).then(function (response) {
          if (response.ok) {
            var copy = response.clone();
            caches.open(CACHE_NAME).then(function (cache) {
              cache.put(request, copy);
            });
          }
          return response;
        });
      })
    );
  }
});
