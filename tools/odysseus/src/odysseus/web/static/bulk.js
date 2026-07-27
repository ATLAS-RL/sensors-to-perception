// Per-section selection sets that survive HTMX swaps. Checkboxes inside
// polled fragments are re-applied from the set on htmx:afterSwap, and
// toolbar buttons submit the union of all sets to the chosen bulk endpoint.
// Selections are mirrored to localStorage so they also survive full page
// reloads.

(function () {
  const sections = ["queued", "running", "recent"];
  const storageKey = (s) => "odysseus.bulk." + s;

  function loadSet(s) {
    try {
      const raw = localStorage.getItem(storageKey(s));
      return raw ? new Set(JSON.parse(raw)) : new Set();
    } catch (e) {
      return new Set();
    }
  }

  function saveSet(s) {
    try {
      localStorage.setItem(storageKey(s), JSON.stringify([...selected[s]]));
    } catch (e) {
      // Quota or disabled storage — selection still works in-memory.
    }
  }

  const selected = Object.fromEntries(sections.map((s) => [s, loadSet(s)]));

  function updateCount() {
    const n = sections.reduce((acc, s) => acc + selected[s].size, 0);
    const el = document.querySelector("#bulk-toolbar .selcount");
    if (el) el.textContent = n + " selected";
  }

  function applySelections(root) {
    root.querySelectorAll("input.row-select").forEach((cb) => {
      const s = cb.dataset.section;
      if (selected[s] && selected[s].has(cb.value)) cb.checked = true;
    });
  }

  function flashToolbar(msg) {
    const el = document.querySelector("#bulk-toolbar .selcount");
    if (!el) return;
    el.textContent = msg;
    setTimeout(updateCount, 2000);
  }

  document.addEventListener("change", (e) => {
    const t = e.target;
    if (t.classList && t.classList.contains("row-select")) {
      const s = t.dataset.section;
      if (!selected[s]) return;
      if (t.checked) selected[s].add(t.value);
      else selected[s].delete(t.value);
      saveSet(s);
      updateCount();
    } else if (t.classList && t.classList.contains("select-all")) {
      const s = t.dataset.section;
      const scope = t.closest("section[data-section='" + s + "']");
      if (!scope) return;
      scope.querySelectorAll("input.row-select").forEach((cb) => {
        cb.checked = t.checked;
        if (t.checked) selected[s].add(cb.value);
        else selected[s].delete(cb.value);
      });
      saveSet(s);
      updateCount();
    }
  });

  document.addEventListener("htmx:afterSwap", (e) => {
    applySelections(e.target);
  });

  document.addEventListener("DOMContentLoaded", () => {
    applySelections(document);
    updateCount();
  });

  document.addEventListener("click", (e) => {
    const clearBtn = e.target.closest("#bulk-clear");
    if (clearBtn) {
      sections.forEach((s) => {
        selected[s].clear();
        try {
          localStorage.removeItem(storageKey(s));
        } catch (_) {
          // Ignore storage failures.
        }
      });
      document.querySelectorAll("input.row-select").forEach((cb) => {
        cb.checked = false;
      });
      updateCount();
      return;
    }
    const btn = e.target.closest("button[data-bulk]");
    if (!btn) return;
    const form = document.getElementById("bulk-form");
    if (!form) return;
    const ids = sections.flatMap((s) => Array.from(selected[s]));
    if (ids.length === 0) {
      flashToolbar("select at least one task");
      return;
    }
    form.querySelectorAll("input.bulk-hidden").forEach((n) => n.remove());
    ids.forEach((id) => {
      const h = document.createElement("input");
      h.type = "hidden";
      h.name = "task_ids";
      h.value = id;
      h.className = "bulk-hidden";
      form.appendChild(h);
    });
    form.action = btn.dataset.bulk;
    form.submit();
  });
})();
