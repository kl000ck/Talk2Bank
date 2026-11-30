const state = {
  sessionId: localStorage.getItem("talk2bank-session") || crypto.randomUUID(),
  transactions: [],
  pending: null,
  filter: "all",
};
localStorage.setItem("talk2bank-session", state.sessionId);
const $ = (s) => document.querySelector(s),
  $$ = (s) => [...document.querySelectorAll(s)];
const money = (value, compact = false) => {
  const n = Number(value || 0);
  if (compact && Math.abs(n) >= 100000)
    return `${(n / 1000).toLocaleString("ru-RU", { maximumFractionDigits: 1 })}k ₽`;
  return `${n.toLocaleString("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} ₽`;
};
const escapeHtml = (v) =>
  String(v ?? "").replace(
    /[&<>'"]/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;" })[
        c
      ],
  );
async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok)
    throw new Error((await response.text()) || `Ошибка ${response.status}`);
  return response.json();
}
function toast(message, type = "") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("#toastContainer").append(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transform = "translateY(8px)";
    setTimeout(() => el.remove(), 300);
  }, 3500);
}
function renderBars() {
  const values = [
    [42, 19],
    [58, 25],
    [38, 32],
    [70, 28],
    [52, 34],
    [82, 45],
    [65, 30],
    [92, 39],
    [76, 51],
    [88, 44],
    [96, 36],
    [78, 28],
    [100, 52],
    [82, 39],
    [73, 30],
    [89, 44],
    [67, 28],
    [76, 35],
    [93, 47],
    [74, 33],
    [88, 46],
    [61, 29],
    [70, 37],
    [84, 42],
    [96, 36],
    [79, 48],
    [91, 41],
    [100, 55],
  ];
  $("#cashflowBars").innerHTML = values
    .map(
      ([a, b]) =>
        `<div class="bar-group"><i style="height:${a}%"></i><i style="height:${b}%"></i></div>`,
    )
    .join("");
}
function txIcon(tx) {
  const n = (tx.counterparty_name || "?").replace(/[«»"']/g, "").trim();
  return escapeHtml(n.slice(0, 1).toUpperCase());
}
function renderTransactions() {
  const rows = state.transactions.filter(
    (t) =>
      state.filter === "all" ||
      (state.filter === "in" ? Number(t.amount) > 0 : Number(t.amount) < 0),
  );
  if (!rows.length) {
    $("#transactionRows").innerHTML =
      '<div class="empty-state">Операций не найдено</div>';
    return;
  }
  $("#transactionRows").innerHTML = rows
    .slice(0, 6)
    .map((tx, i) => {
      const incoming = Number(tx.amount) > 0;
      const date = new Date(`${tx.date}T12:00:00`).toLocaleDateString("ru-RU", {
        day: "2-digit",
        month: "short",
      });
      return `<div class="transaction-row" style="animation-delay:${i * 35}ms"><div class="tx-name"><span class="tx-avatar">${txIcon(tx)}</span><div>${escapeHtml((tx.counterparty_name || "Операция").replace(/[«»]/g, ""))}<small>${escapeHtml(tx.purpose)}</small></div></div><span class="tx-date">${date}</span><span class="tx-amount" style="color:${incoming ? "#41966a" : "inherit"}">${incoming ? "+" : ""}${money(tx.amount)}</span><span class="tx-status ${incoming ? "" : "out"}">${incoming ? "Зачислено" : "Проведено"}</span></div>`;
    })
    .join("");
}
function renderActivity(logs) {
  const items = (logs || [])
    .filter((x) =>
      [
        "payment_executed",
        "payment_cancelled",
        "chat_response",
        "startup",
      ].includes(x.event),
    )
    .slice(-3)
    .reverse();
  const defaults = [
    ["green", "Система готова к работе", "только что"],
    ["", "Данные синхронизированы", "2 мин назад"],
    ["", "Безопасное соединение", "сегодня"],
  ];
  const data = items.length
    ? items.map((x) => [
        x.event === "payment_executed" ? "green" : "",
        x.event === "payment_executed"
          ? "Платёж успешно проведён"
          : x.event === "payment_cancelled"
            ? "Платёж отменён"
            : "Ассистент обработал запрос",
        "недавно",
      ])
    : defaults;
  $("#activityItems").innerHTML = data
    .map(
      (x) =>
        `<div><i class="activity-dot ${x[0]}"></i><span>${x[1]}</span><time>${x[2]}</time></div>`,
    )
    .join("");
}
async function loadDashboard() {
  try {
    const [account, txData, logs] = await Promise.all([
      api("/account"),
      api("/transactions?limit=50"),
      api("/logs?limit=100"),
    ]);
    $("#balanceValue").innerHTML =
      `${Number(account.balance).toLocaleString("ru-RU", { minimumFractionDigits: 2 })} <small>₽</small>`;
    $("#incomeValue").textContent = money(txData.total_in, true);
    $("#expenseValue").textContent = money(
      Math.abs(Number(txData.total_out)),
      true,
    );
    state.transactions = txData.transactions || [];
    renderTransactions();
    renderActivity(logs);
    renderBars();
    document.body.classList.add("loaded");
  } catch (e) {
    toast("Не удалось загрузить данные банка");
    console.error(e);
  }
}
function openAssistant() {
  $("#chatDrawer").classList.add("open");
  setTimeout(() => $("#chatInput").focus(), 350);
}
function closeAssistant() {
  $("#chatDrawer").classList.remove("open");
}
function appendMessage(role, text, steps = []) {
  const box = document.createElement("div");
  box.className = `chat-message ${role}`;
  const avatar =
    role === "assistant"
      ? '<div class="message-avatar">✦</div>'
      : '<div class="message-avatar"></div>';
  let extra = "";
  if (steps?.length) {
    extra = `<button class="steps-toggle">Цепочка шагов · ${steps.length} ›</button><div class="step-list" hidden>${steps.map((s) => `<div>${s.ok ? "✓" : "!"} ${escapeHtml(s.title)}</div>`).join("")}</div>`;
  }
  box.innerHTML = `${avatar}<div><span class="message-time">${role === "user" ? "сейчас" : "только что"}</span><p>${escapeHtml(text).replace(/\n/g, "<br>")}</p>${extra}</div>`;
  $("#chatMessages").append(box);
  box.querySelector(".steps-toggle")?.addEventListener("click", (e) => {
    const list = e.currentTarget.nextElementSibling;
    list.hidden = !list.hidden;
    e.currentTarget.textContent = list.hidden
      ? `Цепочка шагов · ${steps.length} ›`
      : `Цепочка шагов · ${steps.length} ⌄`;
  });
  $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
}
function showPending(pending) {
  if (state.pendingEl) state.pendingEl.remove(); // новый черновик заменяет старый
  state.pending = pending;
  const d = pending.draft;
  const html = `<div class="pending-card"><strong>Платёж подготовлен</strong><dl><div><dt>Получатель</dt><dd>${escapeHtml(d.counterparty.name)}</dd></div><div><dt>Сумма</dt><dd>${money(d.amount)}</dd></div><div><dt>Назначение</dt><dd>${escapeHtml(d.purpose)}</dd></div><div><dt>Остаток после</dt><dd>${money(d.balance_after)}</dd></div></dl><div class="pending-actions"><button class="reject" data-confirm="false">Отменить</button><button class="approve" data-confirm="true">Подтвердить</button></div></div>`;
  const msg = document.createElement("div");
  msg.className = "chat-message assistant";
  msg.innerHTML = `<div class="message-avatar">✦</div><div><span class="message-time">только что</span>${html}</div>`;
  $("#chatMessages").append(msg);
  state.pendingEl = msg;
  msg
    .querySelectorAll("[data-confirm]")
    .forEach((b) =>
      b.addEventListener("click", () =>
        confirmPayment(b.dataset.confirm === "true", msg),
      ),
    );
  $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
}
async function sendPrompt(prompt) {
  if (!prompt?.trim()) return;
  openAssistant();
  appendMessage("user", prompt);
  $("#chatInput").value = "";
  const typing = document.createElement("div");
  typing.className = "chat-message assistant typing";
  typing.innerHTML =
    '<div class="message-avatar">✦</div><div><p>Анализирую запрос <span class="dots">•••</span></p></div>';
  $("#chatMessages").append(typing);
  try {
    const data = await api("/chat", {
      method: "POST",
      body: JSON.stringify({ session_id: state.sessionId, message: prompt }),
    });
    typing.remove();
    appendMessage("assistant", data.message, data.steps);
    if (data.resolved_action) {
      // «да/нет» напечатано в чате: карточка больше не нужна
      if (state.pendingEl) state.pendingEl.remove();
      state.pendingEl = null;
      state.pending = null;
      toast(
        data.resolved_action.status === "confirmed" ? "Платёж успешно проведён" : "Платёж отменён",
        data.resolved_action.status === "confirmed" ? "success" : "",
      );
      loadDashboard();
    }
    if (data.pending_action) showPending(data.pending_action);
    if (data.status === "answer" || data.status === "error") loadDashboard();
  } catch (e) {
    typing.remove();
    appendMessage(
      "assistant",
      "Не удалось связаться с банковским сервисом. Попробуйте ещё раз.",
    );
    toast("Ошибка соединения");
  }
}
async function confirmPayment(confirm, element) {
  const action = state.pending;
  if (!action) return;
  try {
    const result = await api("/confirm-action", {
      method: "POST",
      body: JSON.stringify({ action_id: action.action_id, confirm }),
    });
    element.innerHTML = `<div class="message-avatar">✦</div><div><span class="message-time">только что</span><p>${escapeHtml(result.message)}</p></div>`;
    state.pending = null;
    state.pendingEl = null;
    toast(
      confirm ? "Платёж успешно проведён" : "Платёж отменён",
      confirm ? "success" : "",
    );
    loadDashboard();
  } catch (e) {
    toast("Не удалось подтвердить операцию");
  }
}
function openPaymentModal() {
  openAssistant();
  sendPrompt("Подготовь черновик нового платежа");
}
function toggleTheme() {
  document.body.classList.toggle("dark");
  localStorage.setItem(
    "talk2bank-theme",
    document.body.classList.contains("dark") ? "dark" : "light",
  );
}
function openPalette() {
  const p = $("#commandPalette");
  p.classList.add("open");
  setTimeout(() => $("#paletteInput").focus(), 100);
}
function closePalette() {
  $("#commandPalette").classList.remove("open");
}
document.addEventListener("DOMContentLoaded", () => {
  if (localStorage.getItem("talk2bank-theme") === "dark")
    document.body.classList.add("dark");
  loadDashboard();
  $$("[data-prompt]").forEach((b) =>
    b.addEventListener("click", () => sendPrompt(b.dataset.prompt)),
  );
  $("#openAssistant").addEventListener("click", openAssistant);
  $("#closeAssistant").addEventListener("click", closeAssistant);
  $("#drawerBackdrop").addEventListener("click", closeAssistant);
  $("#chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendPrompt($("#chatInput").value);
  });
  $("#themeToggle").addEventListener("click", toggleTheme);
  $("#newPaymentBtn").addEventListener("click", openPaymentModal);
  $("#mobileMenu").addEventListener("click", () =>
    $("#sidebar").classList.toggle("open"),
  );
  $("#searchTrigger").addEventListener("click", openPalette);
  $("#notificationBtn").addEventListener("click", () =>
    toast("Новых уведомлений нет"),
  );
  $$(".filter-btn").forEach((b) =>
    b.addEventListener("click", () => {
      $$(".filter-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.filter = b.dataset.filter;
      renderTransactions();
    }),
  );
  $$("[data-scroll]").forEach((b) =>
    b.addEventListener("click", () =>
      document
        .getElementById(b.dataset.scroll)
        ?.scrollIntoView({ behavior: "smooth" }),
    ),
  );
  $("#cancelModal").addEventListener("click", () =>
    $("#confirmModal").classList.remove("open"),
  );
  $("#rejectPayment").addEventListener("click", () =>
    $("#confirmModal").classList.remove("open"),
  );
  $("#approvePayment").addEventListener("click", () => {
    $("#confirmModal").classList.remove("open");
    toast("Откройте ассистента, чтобы создать платёж");
  });
  $(".palette-backdrop").addEventListener("click", closePalette);
  $$("[data-command]").forEach((b) =>
    b.addEventListener("click", () => {
      closePalette();
      if (b.dataset.command === "assistant") openAssistant();
      if (b.dataset.command === "payment") openPaymentModal();
      if (b.dataset.command === "theme") toggleTheme();
    }),
  );
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openPalette();
    }
    if (e.key === "Escape") {
      closePalette();
      closeAssistant();
    }
  });
});
