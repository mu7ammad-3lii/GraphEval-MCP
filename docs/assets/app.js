/* Progressive enhancement for the GraphEval-MCP case study. No dependencies. */
(function () {
  "use strict";

  var root = document.documentElement;
  var $ = function (selector, scope) { return (scope || document).querySelector(selector); };
  var $$ = function (selector, scope) { return Array.prototype.slice.call((scope || document).querySelectorAll(selector)); };

  /* ---------- Header state ---------- */
  var header = $(".site-header");
  if (header) {
    var updateHeader = function () {
      header.classList.toggle("is-scrolled", window.scrollY > 8);
    };
    updateHeader();
    window.addEventListener("scroll", updateHeader, { passive: true });
  }

  /* ---------- Theme ---------- */
  var darkQuery = window.matchMedia("(prefers-color-scheme: dark)");

  function currentTheme() {
    return root.dataset.theme || (darkQuery.matches ? "dark" : "light");
  }

  function paintThemeUI() {
    var isDark = currentTheme() === "dark";
    var label = isDark ? "Switch to light theme" : "Switch to dark theme";
    $$("[data-theme-toggle]").forEach(function (button) {
      button.setAttribute("aria-label", label);
      button.setAttribute("title", label);
    });
    $$("meta[name='theme-color']").forEach(function (meta) {
      meta.setAttribute("content", isDark ? "#0c0d0f" : "#f2eee6");
    });
  }

  function setTheme(theme, persist) {
    root.dataset.theme = theme;
    if (persist !== false) {
      try { localStorage.setItem("theme", theme); } catch (error) { /* ignore */ }
    }
    paintThemeUI();
  }

  $$("[data-theme-toggle]").forEach(function (button) {
    button.addEventListener("click", function () {
      setTheme(currentTheme() === "dark" ? "light" : "dark");
    });
  });
  if (darkQuery.addEventListener) {
    darkQuery.addEventListener("change", paintThemeUI);
  } else if (darkQuery.addListener) {
    darkQuery.addListener(paintThemeUI);
  }
  paintThemeUI();

  /* ---------- Mobile menu ---------- */
  $$(".mobile-menu").forEach(function (details) {
    var summary = $("summary", details);
    var menu = $(".mobile-nav", details);
    if (menu) {
      menu.addEventListener("click", function (event) {
        if (event.target.closest("a")) details.open = false;
      });
    }
    document.addEventListener("click", function (event) {
      if (details.open && !details.contains(event.target)) details.open = false;
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && details.open) {
        details.open = false;
        if (summary) summary.focus();
      }
    });
  });

  /* ---------- Toast + clipboard helpers ---------- */
  var toastEl = $("#toast");
  var toastTimer;
  function showToast(message) {
    if (!toastEl) return;
    toastEl.textContent = message;
    toastEl.classList.add("is-visible");
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(function () {
      toastEl.classList.remove("is-visible");
    }, 2800);
  }

  function legacyCopy(text) {
    var area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.className = "sr-only";
    document.body.appendChild(area);
    area.select();
    var ok = false;
    try { ok = document.execCommand("copy"); } catch (error) { ok = false; }
    area.remove();
    return ok;
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).then(
        function () { return true; },
        function () { return legacyCopy(text); }
      );
    }
    return Promise.resolve(legacyCopy(text));
  }

  function copyEmail(email, sourceButton) {
    copyText(email).then(function (ok) {
      if (ok) {
        showToast("Email copied — " + email);
        if (sourceButton) {
          var label = $(".copy-label", sourceButton);
          if (label) {
            var original = label.dataset.original || label.textContent;
            label.dataset.original = original;
            label.textContent = "Copied";
            window.clearTimeout(sourceButton._copyTimer);
            sourceButton._copyTimer = window.setTimeout(function () {
              label.textContent = original;
            }, 1800);
          }
        }
      } else {
        showToast("Couldn't copy automatically — " + email);
      }
    });
  }

  $$("[data-copy-email]").forEach(function (button) {
    button.addEventListener("click", function () {
      copyEmail(button.dataset.email || "", button);
    });
  });

  $$("[data-copy-command]").forEach(function (button) {
    button.addEventListener("click", function () {
      var target = document.getElementById(button.dataset.copyCommand || "");
      if (!target) return;
      var text = target.textContent.replace(/\s+\n/g, "\n").trim();
      copyText(text).then(function (ok) {
        if (ok) {
          var original = button.textContent;
          button.textContent = "Copied";
          showToast("Commands copied");
          window.clearTimeout(button._copyTimer);
          button._copyTimer = window.setTimeout(function () {
            button.textContent = original;
          }, 1800);
        } else {
          showToast("Couldn't copy commands automatically");
        }
      });
    });
  });

  /* ---------- Architecture tabs ---------- */
  $$("[data-arch-tabs]").forEach(function (stack) {
    var tabs = $$("[data-arch-tab]", stack);
    var panels = $$("[data-arch-panel]", stack);
    if (!tabs.length || !panels.length) return;

    var selectTab = function (tab, focus) {
      tabs.forEach(function (item) {
        var isSelected = item === tab;
        item.setAttribute("aria-selected", isSelected ? "true" : "false");
        item.setAttribute("tabindex", isSelected ? "0" : "-1");
      });
      panels.forEach(function (panel) {
        panel.hidden = panel.id !== tab.getAttribute("aria-controls");
      });
      if (focus) tab.focus();
    };

    tabs.forEach(function (tab, index) {
      tab.addEventListener("click", function () { selectTab(tab, false); });
      tab.addEventListener("keydown", function (event) {
        var next = null;
        if (event.key === "ArrowRight" || event.key === "ArrowDown") {
          next = tabs[(index + 1) % tabs.length];
        } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
          next = tabs[(index - 1 + tabs.length) % tabs.length];
        } else if (event.key === "Home") {
          next = tabs[0];
        } else if (event.key === "End") {
          next = tabs[tabs.length - 1];
        }
        if (next) {
          event.preventDefault();
          selectTab(next, true);
        }
      });
    });

    var initial = tabs.filter(function (tab) {
      return tab.getAttribute("aria-selected") === "true";
    })[0] || tabs[0];
    selectTab(initial, false);
  });

  /* ---------- Command palette ---------- */
  var dialog = $("#command-palette");
  if (dialog && typeof dialog.showModal === "function") {
    var input = $("#cmd-input", dialog);
    var list = $("#cmd-list", dialog);
    var items = list ? $$(".cmd-item", list) : [];
    var emptyState = $("#cmd-empty", dialog);
    var labels = list ? $$(".cmd-group-label", list) : [];
    var visibleItems = items.slice();
    var activeIndex = 0;
    var lastFocused = null;

    var isApple = /Mac|iPhone|iPad|iPod/.test(navigator.platform || navigator.userAgent || "");
    $$("[data-kbd]").forEach(function (kbd) {
      kbd.textContent = isApple ? "⌘K" : "Ctrl K";
    });

    var setActive = function (index) {
      visibleItems.forEach(function (item, itemIndex) {
        item.setAttribute("aria-selected", itemIndex === index ? "true" : "false");
      });
      activeIndex = index;
      var current = visibleItems[index];
      if (current) {
        input.setAttribute("aria-activedescendant", current.id);
        current.scrollIntoView({ block: "nearest" });
      } else {
        input.removeAttribute("aria-activedescendant");
      }
    };

    var applyFilter = function () {
      var query = (input.value || "").trim().toLowerCase();
      var words = query.split(/\s+/).filter(Boolean);
      items.forEach(function (item) {
        var haystack = ((item.dataset.keywords || "") + " " + item.textContent).toLowerCase();
        item.hidden = !words.every(function (word) { return haystack.indexOf(word) !== -1; });
      });
      labels.forEach(function (label) {
        var anyVisible = false;
        var next = label.nextElementSibling;
        while (next && !next.classList.contains("cmd-group-label")) {
          if (next.classList.contains("cmd-item") && !next.hidden) {
            anyVisible = true;
            break;
          }
          next = next.nextElementSibling;
        }
        label.hidden = !anyVisible;
      });
      visibleItems = items.filter(function (item) { return !item.hidden; });
      if (emptyState) emptyState.hidden = visibleItems.length > 0;
      setActive(0);
    };

    var openPalette = function (trigger) {
      lastFocused = trigger || document.activeElement;
      if (!dialog.open) dialog.showModal();
      input.value = "";
      applyFilter();
      window.setTimeout(function () { input.focus(); }, 0);
    };

    var executeItem = function (item) {
      if (!item) return;
      var action = item.dataset.action;
      var href = item.dataset.href;
      var external = item.dataset.external === "true";

      if (action === "theme") {
        setTheme(currentTheme() === "dark" ? "light" : "dark");
        dialog.close();
        showToast("Theme switched to " + currentTheme());
        return;
      }
      if (action === "copy-email") {
        dialog.close();
        copyEmail(item.dataset.email || "");
        return;
      }
      if (href) {
        dialog.close();
        if (external) {
          window.open(href, "_blank", "noopener,noreferrer");
        } else {
          window.location.href = href;
        }
      }
    };

    $$("[data-cmd-open]").forEach(function (trigger) {
      trigger.addEventListener("click", function () { openPalette(trigger); });
    });
    $$("[data-cmd-close]").forEach(function (button) {
      button.addEventListener("click", function () { dialog.close(); });
    });

    document.addEventListener("keydown", function (event) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        if (dialog.open) dialog.close();
        else openPalette(document.activeElement);
      }
    });

    dialog.addEventListener("click", function (event) {
      if (event.target === dialog) dialog.close();
    });
    dialog.addEventListener("close", function () {
      if (lastFocused && typeof lastFocused.focus === "function") lastFocused.focus();
    });

    input.addEventListener("input", applyFilter);
    input.addEventListener("keydown", function (event) {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        if (visibleItems.length) setActive((activeIndex + 1) % visibleItems.length);
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        if (visibleItems.length) setActive((activeIndex - 1 + visibleItems.length) % visibleItems.length);
      } else if (event.key === "Enter") {
        event.preventDefault();
        if (visibleItems[activeIndex]) executeItem(visibleItems[activeIndex]);
      } else if (event.key === "Home") {
        event.preventDefault();
        if (visibleItems.length) setActive(0);
      } else if (event.key === "End") {
        event.preventDefault();
        if (visibleItems.length) setActive(visibleItems.length - 1);
      }
    });
    if (list) {
      list.addEventListener("click", function (event) {
        var item = event.target.closest(".cmd-item");
        if (item) executeItem(item);
      });
      list.addEventListener("mousemove", function (event) {
        var item = event.target.closest(".cmd-item");
        if (!item || item.hidden) return;
        var index = visibleItems.indexOf(item);
        if (index !== -1 && index !== activeIndex) setActive(index);
      });
    }
  }
})();
