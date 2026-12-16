/** ⌘K command palette for the canvas shell with deterministic risk ranking & ARIA combobox. */

const escapeHtml = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const RISK_BONUS = {
  view: 3.0,
  parameter: 2.5,
  commit: 0.0,
  control: -0.5,
  destructive: -4.0,
};

function isCmdEnabled(cmd) {
  if (typeof cmd?.enabled === "function") return Boolean(cmd.enabled());
  if (typeof cmd?.enabled === "boolean") return cmd.enabled;
  return true;
}

function score(cmd, q) {
  if (!q) return 1;
  const detailText = cmd.matchDetail === false ? "" : cmd.detail || "";
  const hay = `${cmd.label} ${detailText} ${cmd.keywords || ""} ${cmd.aliases || ""} ${cmd.group || ""}`.toLowerCase();
  const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
  let total = 0;
  for (const t of terms) {
    const i = hay.indexOf(t);
    if (i < 0) return 0;
    total += cmd.label.toLowerCase().includes(t) ? 3 : 1;
    if (i === 0) total += 1;
  }
  total += RISK_BONUS[cmd.risk || "commit"] ?? 0;
  if (!isCmdEnabled(cmd)) total -= 1.5;
  return Math.max(0.25, total);
}

export function initCommandPalette({ getCommands, resolveDynamicCommands = null, onRun }) {
  const root = document.createElement("div");
  root.className = "cs-palette-root";
  root.hidden = true;
  root.innerHTML = `
    <div class="cs-palette-scrim"></div>
    <div class="cs-palette" role="dialog" aria-modal="true" aria-label="命令面板">
      <div class="cs-palette-input">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/></svg>
        <input id="cs-palette-input" type="text" role="combobox" aria-expanded="true" aria-autocomplete="list" aria-haspopup="listbox" placeholder="搜索命令，或输入：曝光 +0.35 / MAS 背景 0.18 / 创建快照 自然版" aria-label="搜索命令" aria-controls="cs-palette-list" autocomplete="off" spellcheck="false" />
        <kbd>esc</kbd>
      </div>
      <div id="cs-palette-list" class="cs-palette-list" role="listbox" aria-label="命令结果"></div>
    </div>`;
  document.body.appendChild(root);

  const input = root.querySelector("input");
  const list = root.querySelector(".cs-palette-list");
  let all = [];
  let items = [];
  let active = 0;
  let lastFocus = null;

  function render() {
    const q = input.value.trim();
    const dynamic = q && typeof resolveDynamicCommands === "function" ? resolveDynamicCommands(q) || [] : [];
    const baseRanked = all
      .map((c, i) => ({ c, s: score(c, q), i }))
      .filter((x) => x.s > 0)
      .sort((a, b) => (q ? b.s - a.s || a.i - b.i : a.i - b.i))
      .map((x) => x.c);
    items = [...dynamic, ...baseRanked].slice(0, 120);
    active = Math.min(active, Math.max(0, items.length - 1));
    if (!items.length) {
      input.removeAttribute("aria-activedescendant");
      list.innerHTML = `<div class="cs-palette-empty" role="status">没有匹配“${escapeHtml(q)}”的命令。试试“拉伸”“曝光”“保护星点”或“取消”。</div>`;
      return;
    }
    let group = "";
    list.innerHTML = items
      .map((c, i) => {
        const head = !q && c.group !== group ? `<div class="cs-palette-group">${escapeHtml((group = c.group))}</div>` : "";
        const enabled = isCmdEnabled(c);
        const riskCls = c.risk === "destructive" ? " risk-destructive" : "";
        const disabledCls = enabled ? "" : " is-disabled";
        const detail = !enabled && c.disabledReason ? c.disabledReason : (c.detail || (q ? c.group : ""));
        return `${head}<div class="cs-palette-item${i === active ? " active" : ""}${riskCls}${disabledCls}" role="option" id="cs-pi-${i}" aria-selected="${i === active}" aria-disabled="${!enabled}" data-i="${i}">
          <span class="cs-pi-label">${escapeHtml(c.label)}</span><span class="cs-pi-detail">${escapeHtml(detail)}</span>${c.key ? `<kbd>${escapeHtml(c.key)}</kbd>` : ""}</div>`;
      })
      .join("");
    input.setAttribute("aria-activedescendant", `cs-pi-${active}`);
    list.querySelector(".cs-palette-item.active")?.scrollIntoView({ block: "nearest" });
  }

  function open() {
    if (!root.hidden) return;
    lastFocus = document.activeElement;
    all = getCommands();
    input.value = "";
    active = 0;
    root.hidden = false;
    input.setAttribute("aria-expanded", "true");
    render();
    input.focus();
  }

  function close() {
    if (root.hidden) return;
    root.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
    lastFocus?.focus?.();
  }

  function run(cmd) {
    if (!cmd) return;
    if (!isCmdEnabled(cmd)) return;
    close();
    onRun(cmd);
  }

  input.addEventListener("input", () => {
    active = 0;
    render();
  });
  input.addEventListener("keydown", (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Tab") {
      e.preventDefault();
      input.focus();
    } else if (e.key === "ArrowDown") {
      if (items.length) active = Math.min(items.length - 1, active + 1);
      render();
      e.preventDefault();
    } else if (e.key === "ArrowUp") {
      if (items.length) active = Math.max(0, active - 1);
      render();
      e.preventDefault();
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (items.length && items[active]) {
        run(items[active]);
      }
    } else if (e.key === "Escape") {
      close();
      e.preventDefault();
    }
    e.stopPropagation();
  });
  list.addEventListener("click", (e) => {
    const el = e.target.closest(".cs-palette-item");
    if (el) run(items[Number(el.dataset.i)]);
  });
  root.querySelector(".cs-palette-scrim").addEventListener("click", close);

  return { open, close, isOpen: () => !root.hidden };
}
