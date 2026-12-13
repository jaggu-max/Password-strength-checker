(function () {
  "use strict";

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/service-worker.js").catch(function (error) {
      console.error("Service worker registration failed:", error);
    });
  }

  var installButton = document.getElementById("install-app");
  if (!installButton) return;

  var installPrompt = null;
  window.addEventListener("beforeinstallprompt", function (event) {
    event.preventDefault();
    installPrompt = event;
    installButton.hidden = false;
  });

  installButton.addEventListener("click", function () {
    if (!installPrompt) return;

    installButton.disabled = true;
    installPrompt.prompt();
    installPrompt.userChoice.then(function () {
      installPrompt = null;
      installButton.hidden = true;
      installButton.disabled = false;
    }).catch(function (error) {
      console.error("App installation prompt failed:", error);
      installButton.disabled = false;
    });
  });

  window.addEventListener("appinstalled", function () {
    installPrompt = null;
    installButton.hidden = true;
  });
})();
