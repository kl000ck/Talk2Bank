const state = {
  sessionId: localStorage.getItem("talk2bank-session") || crypto.randomUUID(),
  transactions: [],
  pending: null,
  filter: "all",
  user: null,
  logs: [],
  analytics: null,
  showAllTransactions: false,
  transactionCount: 0,
  maxPayment: 1000000,
};
localStorage.setItem("talk2bank-session", state.sessionId);
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const money = (value, compact = false) => {
  const number = Number(value || 0);
  if (compact && Math.abs(number) >= 100000)
    return `${(number / 1000).toLocaleString("ru-RU", { maximumFractionDigits: 1 })}k BYN`;
  return `${number.toLocaleString("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} BYN`;
};
const escapeHtml = (value) =>
  String(value ?? "").replace(
    /[&<>'"]/g,
    (char) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        "'": "&#39;",
        '"': "&quot;",
      })[char],
  );

async function api(path, options = {}) {
  const response = await fetch(path, {
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let message = `Ошибка ${response.status}`;
    try {
      message = (await response.json()).detail || message;
    } catch {
      /* plain response */
    }
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return response.json();
}
function toast(message, type = "") {
  const element = document.createElement("div");
  element.className = `toast ${type}`;
  element.textContent = message;
  $("#toastContainer").append(element);
  setTimeout(() => {
    element.style.opacity = "0";
    element.style.transform = "translateY(8px)";
    setTimeout(() => element.remove(), 300);
  }, 3500);
}
function setAuthError(message = "") {
  $("#authError").textContent = message;
}
function showAuth(show) {
  $("#authScreen").hidden = !show;
  document.body.classList.toggle("auth-visible", show);
}
function setAuthTab(tab) {
  $$(".auth-tab").forEach((button) =>
    button.classList.toggle("active", button.dataset.authTab === tab),
  );
  const register = tab === "register";
  $("#loginForm").hidden = register;
  $("#registerForm").hidden = !register;
  $("#authTitle").textContent = register
    ? "Создайте аккаунт"
    : "С возвращением";
  $("#authSubtitle").textContent = register
    ? "Начните управлять финансами бизнеса проще."
    : "Войдите, чтобы продолжить работу с финансами.";
  $(".auth-copy .eyebrow").textContent = register
    ? "НОВЫЙ АККАУНТ"
    : "ДОБРО ПОЖАЛОВАТЬ";
  setAuthError();
}
function populateUser(user) {
  state.user = user;
  const name = user.username || user.email.split("@")[0];
  const initials = name
    .split(/[ ._-]/)
    .map((part) => part[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();
  $("#profileName").textContent = name;
  $("#profileAvatar").textContent = initials;
  $("#topAvatar").textContent = initials;
  $("#profileRole").textContent = user.email;
  $("#settingsAccountEmail").textContent = `${user.email} · @${user.username}`;
  const phone = user.phone || "";
  $("#settingsPhoneLabel").textContent =
    phone || "Не указан — без него платежи недоступны";
  $("#settingsPhoneInput").value = phone;
  const now = new Date();
  const greeting =
    now.getHours() < 5
      ? "Доброй ночи"
      : now.getHours() < 12
        ? "Доброе утро"
        : now.getHours() < 18
          ? "Добрый день"
          : "Добрый вечер";
  $("#welcomeDate").textContent = now
    .toLocaleDateString("ru-RU", {
      weekday: "long",
      day: "numeric",
      month: "long",
      year: "numeric",
    })
    .toUpperCase();
  $(".welcome-row h1").innerHTML =
    `${greeting}, ${escapeHtml(name)} <span>✦</span>`;
}
async function savePhone() {
  const input = $("#settingsPhoneInput");
  const phone = input.value.trim();
  if (!phone) {
    toast("Введите номер телефона");
    input.focus();
    return;
  }
  try {
    const result = await api("/auth/phone", {
      method: "POST",
      body: JSON.stringify({ phone }),
    });
    populateUser(result.user);
    toast("Телефон сохранён — SMS-подтверждение включено", "success");
  } catch (error) {
    toast(error.message || "Не удалось сохранить номер телефона");
  }
}
async function checkAuth() {
  try {
    const result = await api("/auth/me");
    populateUser(result.user);
    showAuth(false);
    await loadTestMode();
    await loadDashboard();
    await loadChatHistory();
  } catch {
    showAuth(true);
  }
}

async function loadTestMode() {
  try {
    const result = await api("/test-mode/status");
    $("#testModeRow").hidden = !result.enabled;
    $("#testTopUpBtn").dataset.requiresKey = result.requires_key
      ? "true"
      : "false";
    state.maxPayment = Number(result.max_payment_amount || 1000000);
  } catch {
    $("#testModeRow").hidden = true;
  }
}

async function topUpTestBalance() {
  const amount = window.prompt("Сумма тестового пополнения в BYN:", "100000");
  if (amount === null || !amount.trim()) return;
  const purpose =
    window.prompt("Назначение операции:", "Тестовое пополнение") ||
    "Тестовое пополнение";
  const headers = {};
  if ($("#testTopUpBtn").dataset.requiresKey === "true") {
    const key = window.prompt("Ключ тестового режима:");
    if (key === null) return;
    headers["X-Test-Mode-Key"] = key;
  }
  try {
    const result = await api("/test-mode/top-up", {
      method: "POST",
      headers,
      body: JSON.stringify({ amount: amount.replace(",", "."), purpose }),
    });
    toast(`Баланс пополнен на ${money(result.transaction.amount)}`, "success");
    await loadDashboard();
  } catch (error) {
    toast(error.message || "Не удалось пополнить тестовый баланс");
  }
}
async function submitLogin(event) {
  event.preventDefault();
  setAuthError();
  const form = new FormData(event.currentTarget);
  try {
    const result = await api("/auth/login", {
      method: "POST",
      body: JSON.stringify(Object.fromEntries(form)),
    });
    populateUser(result.user);
    showAuth(false);
    await loadDashboard();
    await loadChatHistory();
    toast("Вы успешно вошли", "success");
  } catch (error) {
    setAuthError(error.message);
  }
}
async function submitRegister(event) {
  event.preventDefault();
  setAuthError();
  const form = new FormData(event.currentTarget);
  const data = Object.fromEntries(form);
  if (data.password !== data.password_confirmation) {
    setAuthError("Пароли не совпадают");
    return;
  }
  try {
    const result = await api("/auth/register", {
      method: "POST",
      body: JSON.stringify(data),
    });
    populateUser(result.user);
    showAuth(false);
    await loadDashboard();
    await loadChatHistory();
    toast("Аккаунт создан", "success");
  } catch (error) {
    setAuthError(error.message);
  }
}
async function logout() {
  try {
    await api("/auth/logout", { method: "POST" });
  } finally {
    state.user = null;
    $("#settingsModal").classList.remove("open");
    showAuth(true);
    setAuthTab("login");
  }
}
function renderAnalytics(data) {
  state.analytics = data;
  const daily = data.daily || [];
  const max = Math.max(
    1,
    ...daily.flatMap((item) => [Number(item.income), Number(item.expense)]),
  );
  const visible =
    daily.length > 31
      ? daily.filter((_, index) => index % Math.ceil(daily.length / 30) === 0)
      : daily;
  $("#cashflowBars").innerHTML = visible
    .map(
      (item) =>
        `<div class="bar-group" title="${item.date}: +${money(item.income)} / -${money(item.expense)}"><i style="height:${Math.max(1, (Number(item.income) / max) * 100)}%"></i><i style="height:${Math.max(1, (Number(item.expense) / max) * 100)}%"></i></div>`,
    )
    .join("");
  $("#chartMax").textContent = money(max, true);
  $("#chart75").textContent = money(max * 0.75, true);
  $("#chart50").textContent = money(max * 0.5, true);
  $("#chart25").textContent = money(max * 0.25, true);
  const axis = visible.filter(
    (_, index) =>
      index === 0 ||
      index === visible.length - 1 ||
      index % Math.max(1, Math.floor(visible.length / 5)) === 0,
  );
  $("#chartAxis").innerHTML = axis
    .map(
      (item) =>
        `<span>${new Date(`${item.date}T12:00:00`).toLocaleDateString("ru-RU", { day: "2-digit", month: "short" })}</span>`,
    )
    .join("");
  $("#analyticsSummary").textContent =
    `${data.days} дней · ${money(data.total_income, true)} поступления · ${money(data.total_expense, true)} расходы`;
  const categories = data.categories || [];
  const total = categories.reduce((sum, item) => sum + Number(item.amount), 0);
  const colors = ["supplier", "logistics", "services", "rent"];
  const categoryNames = {
    supplier: "Поставщики",
    logistics: "Логистика",
    services: "Услуги",
    rent: "Аренда",
    tax: "Налоги",
    other: "Другое",
  };
  $("#categoryTotal").textContent = money(total, true);
  $("#categoryList").innerHTML = categories.length
    ? categories
        .slice(0, 4)
        .map(
          (item, index) =>
            `<div><i class="cat ${colors[index]}"></i><span>${categoryNames[item.category] || item.category}</span><b>${total ? Math.round((Number(item.amount) / total) * 100) : 0}%</b></div>`,
        )
        .join("")
    : '<div><i class="cat supplier"></i><span>Нет расходов</span><b>0%</b></div>';
  const stops = categories.slice(0, 4).reduce(
    (result, item, index) => {
      const start = result.end;
      const end = start + (total ? (Number(item.amount) / total) * 100 : 0);
      result.parts.push(
        `${["var(--ink)", "#adada9", "#dededb", "#8e8e89"][index]} ${start}% ${end}%`,
      );
      result.end = end;
      return result;
    },
    { parts: [], end: 0 },
  );
  $("#categoryTotal").closest(".donut").style.background = stops.parts.length
    ? `conic-gradient(${stops.parts.join(", ")})`
    : "conic-gradient(var(--soft) 0 100%)";
}
function txIcon(transaction) {
  return escapeHtml(
    (transaction.counterparty_name || "?")
      .replace(/[«»"']/g, "")
      .trim()
      .slice(0, 1)
      .toUpperCase(),
  );
}
function renderTransactions() {
  const rows = state.transactions.filter((transaction) => {
    const directionMatch =
      state.filter === "all" ||
      (state.filter === "in"
        ? Number(transaction.amount) > 0
        : Number(transaction.amount) < 0);
    return directionMatch;
  });
  if (!rows.length) {
    $("#transactionRows").innerHTML =
      '<div class="empty-state">Операций не найдено</div>';
    $("#loadMore").textContent = "Показать все операции";
    $("#loadMore").disabled = true;
    return;
  }
  $("#loadMore").disabled = false;
  const visibleRows = state.showAllTransactions ? rows : rows.slice(0, 6);
  $("#transactionRows").innerHTML = visibleRows
    .map((transaction, index) => {
      const incoming = Number(transaction.amount) > 0;
      const date = new Date(`${transaction.date}T12:00:00`).toLocaleDateString(
        "ru-RU",
        { day: "2-digit", month: "short" },
      );
      return `<div class="transaction-row" data-tx-id="${escapeHtml(transaction.tx_id)}" style="animation-delay:${index * 35}ms"><div class="tx-name"><span class="tx-avatar">${txIcon(transaction)}</span><div>${escapeHtml((transaction.counterparty_name || "Операция").replace(/[«»]/g, ""))}<small>${escapeHtml(transaction.purpose)}</small></div></div><span class="tx-date">${date}</span><span class="tx-amount" style="color:${incoming ? "#41966a" : "var(--ink)"}">${incoming ? "+" : ""}${money(transaction.amount)}</span><span class="tx-status ${incoming ? "" : "out"}">${incoming ? "Зачислено" : "Проведено"}</span></div>`;
    })
    .join("");
  $("#loadMore").textContent = state.showAllTransactions
    ? `Свернуть список ↑ (${rows.length})`
    : `Показать все операции (${state.transactionCount || rows.length}) →`;
}
function renderActivity(logs) {
  state.logs = logs || [];
  const events = (logs || [])
    .filter((item) =>
      [
        "payment_executed",
        "payment_cancelled",
        "chat_response",
        "startup",
      ].includes(item.event),
    )
    .slice(-3)
    .reverse();
  const defaults = [
    ["green", "Система готова к работе", "только что"],
    ["", "Данные синхронизированы", "2 мин назад"],
    ["", "Безопасное соединение", "сегодня"],
  ];
  const data = events.length
    ? events.map((item) => [
        item.event === "payment_executed" ? "green" : "",
        item.event === "payment_executed"
          ? "Платёж успешно проведён"
          : item.event === "payment_cancelled"
            ? "Платёж отменён"
            : "Ассистент обработал запрос",
        "недавно",
      ])
    : defaults;
  $("#activityItems").innerHTML = data
    .map(
      (item) =>
        `<div><i class="activity-dot ${item[0]}"></i><span>${item[1]}</span><time>${item[2]}</time></div>`,
    )
    .join("");
}
async function loadDashboard() {
  try {
    const [account, transactionData, analyticsData, logs] = await Promise.all([
      api("/account"),
      api("/transactions?limit=100"),
      api("/analytics?days=30"),
      api("/logs?limit=100"),
    ]);
    const maxPayment = Number(state.maxPayment || 1000000);
    const incomingCount = (transactionData.transactions || []).filter(
      (transaction) => Number(transaction.amount) > 0,
    ).length;
    const outgoingCount = (transactionData.transactions || []).filter(
      (transaction) => Number(transaction.amount) < 0,
    ).length;
    $("#balanceValue").innerHTML =
      `${Number(account.balance).toLocaleString("ru-RU", { minimumFractionDigits: 2 })} <small>BYN</small>`;
    $("#balanceOwner").textContent = account.owner || "";
    $("#balanceOwner").title = account.owner || "";
    $("#accountNumber").textContent = account.number || "";
    $("#accountNumber").title = account.number || "";
    $("#accountBank").textContent = [account.bank_name, account.bic]
      .filter(Boolean)
      .join(" · ");
    if (account.owner) $("#profileRole").textContent = account.owner;
    $("#incomeValue").textContent = money(transactionData.total_in, true);
    $("#expenseValue").textContent = money(
      Math.abs(Number(transactionData.total_out)),
      true,
    );
    $("#incomeMeta").textContent = `${incomingCount} операций`;
    $("#expenseMeta").textContent = `${outgoingCount} операций`;
    const used = Math.abs(Number(transactionData.total_out));
    const percentage = Math.min(100, Math.round((used / maxPayment) * 100));
    $("#limitValue").innerHTML =
      `${percentage}<span class="value-unit">%</span>`;
    $("#limitProgress").style.width = `${percentage}%`;
    $("#limitUsed").textContent = `${money(used, true)} использовано`;
    $("#limitMax").textContent = money(maxPayment, true);
    state.transactions = transactionData.transactions || [];
    state.transactionCount = Number(
      transactionData.count || state.transactions.length,
    );
    renderTransactions();
    renderActivity(logs);
    renderAnalytics(analyticsData);
  } catch (error) {
    if (error.status === 401) showAuth(true);
    else toast("Не удалось загрузить данные банка");
  }
}
function eventTitle(item) {
  const titles = {
    chat_request: "Новый запрос ассистенту",
    chat_response: "Ассистент сформировал ответ",
    agent_step: item.title || "Выполнен шаг агента",
    model_call: "Модель обработала запрос",
    query_understood: "AI понял запрос и составил план",
    understanding_error: "AI-понимание недоступно",
    query_rewritten: "Запрос переформулирован",
    tool_call: `Инструмент: ${item.title || "вызов"}`,
    payment_executed: "Платёж проведён",
    payment_cancelled: "Платёж отменён",
    startup: "Сервис запущен",
  };
  return titles[item.event] || item.event;
}
function renderEventLog(filter = "all") {
  const rows = state.logs
    .filter((item) => filter === "all" || item.event === filter)
    .slice()
    .reverse();
  $("#eventLog").innerHTML = rows.length
    ? rows
        .map(
          (item) =>
            `<div class="event-row"><span class="event-mark ${item.level === "ERROR" ? "error" : item.event === "payment_executed" ? "success" : ""}">${item.event === "payment_executed" ? "✓" : "·"}</span><div><b>${escapeHtml(eventTitle(item))}</b><small>${new Date(item.ts).toLocaleString("ru-RU")} · ${escapeHtml(item.level || "INFO")}</small></div><code>${escapeHtml(item.event)}</code></div>`,
        )
        .join("")
    : '<div class="empty-state">Событий пока нет</div>';
}
async function openActivityLog() {
  $("#activityModal").classList.add("open");
  try {
    state.logs = await api("/logs?limit=200");
    renderEventLog($(".log-filter.active")?.dataset.logFilter || "all");
  } catch (error) {
    $("#eventLog").innerHTML =
      `<div class="empty-state">${escapeHtml(error.message || "Журнал временно недоступен")}</div>`;
  }
}
function openAssistant() {
  $("#chatDrawer").classList.add("open");
  setTimeout(() => $("#chatInput").focus(), 350);
}
function closeAssistant() {
  $("#chatDrawer").classList.remove("open");
}
const stepKindNames = {
  classify: "Классификация запроса",
  model_call: "Обращение к модели",
  tool_call: "Запрос к банковскому сервису",
  decision: "Решение агента",
  error: "Ошибка",
};
const stepDetailNames = {
  args: "Параметры запроса",
  result: "Ответ сервиса",
  period: "Период",
  direction: "Направление",
  found: "Найдено операций",
  count: "Количество",
  amount: "Сумма",
  recipient: "Получатель",
  purpose: "Назначение",
  counterparty: "Контрагент",
  source: "Источник",
  options: "Варианты",
  action_id: "Идентификатор действия",
  error: "Ошибка",
};
function stepValue(value) {
  let parsed = value;
  if (typeof value === "string") {
    try {
      parsed = JSON.parse(value);
    } catch {
      parsed = value;
    }
  }
  if (parsed && typeof parsed === "object") {
    return `<pre>${escapeHtml(JSON.stringify(parsed, null, 2))}</pre>`;
  }
  return `<span>${escapeHtml(parsed)}</span>`;
}
function renderStepDetail(detail = {}) {
  const entries = Object.entries(detail);
  if (!entries.length) return "";
  return `<div class="step-details">${entries
    .map(
      ([key, value]) =>
        `<div class="step-detail-row"><b>${escapeHtml(stepDetailNames[key] || key)}</b><div>${stepValue(value)}</div></div>`,
    )
    .join("")}</div>`;
}
function renderStep(step) {
  const status = step.ok ? "✓" : "!";
  const kind = stepKindNames[step.kind] || step.kind || "Шаг";
  const model = step.model ? `<span class="step-model">${escapeHtml(step.model)}</span>` : "";
  return `<details class="trace-step ${step.ok ? "" : "failed"}"><summary><span class="step-status">${status}</span><span class="step-index">${step.index}.</span><span class="step-title">${escapeHtml(step.title)}</span><span class="step-kind">${escapeHtml(kind)}</span>${model}</summary>${renderStepDetail(step.detail)}</details>`;
}
function renderExplanation(explanation) {
  if (!explanation) return "";
  return `<details class="trace-explanation"><summary>Объяснение решения</summary><div>${escapeHtml(explanation).replace(/\n/g, "<br>")}</div></details>`;
}
function appendMessage(role, text, steps = [], explanation = "") {
  const box = document.createElement("div");
  box.className = `chat-message ${role}`;
  const avatar =
    role === "assistant"
      ? '<div class="message-avatar">✦</div>'
      : '<div class="message-avatar"></div>';
  const extra = steps.length
    ? `<details class="trace-chain"><summary>Цепочка шагов · ${steps.length}</summary><div class="step-list">${steps.map(renderStep).join("")}</div></details>`
    : "";
  box.innerHTML = `${avatar}<div><span class="message-time">${role === "user" ? "сейчас" : "только что"}</span><p>${escapeHtml(text).replace(/\n/g, "<br>")}</p>${extra}${renderExplanation(explanation)}</div>`;
  $("#chatMessages").append(box);
  $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
}
async function loadChatHistory() {
  try {
    const result = await api(
      `/chat/history?session_id=${encodeURIComponent(state.sessionId)}`,
    );
    const container = $("#chatMessages");
    container
      .querySelectorAll(".chat-message:not(:first-child)")
      .forEach((message) => message.remove());
     result.messages.forEach((message) =>
      appendMessage(
        message.role === "user" ? "user" : "assistant",
        message.content,
        message.steps || [],
        message.explanation || "",
      ),
    );
  } catch {
    /* новая сессия — пустая история */
  }
}
function showPending(pending) {
  if (state.pendingEl) state.pendingEl.remove(); // новый черновик заменяет старый
  state.pending = pending;
  const draft = pending.draft;
  const message = document.createElement("div");
  message.className = "chat-message assistant";
  const sms = pending.sms_required
    ? `
    <div class="sms-confirm">
      <div class="sms-hint"><span>▣</span><span>Код подтверждения отправлен на <b data-sms-phone>${escapeHtml(pending.phone_masked || state.user?.phone || "ваш номер")}</b></span></div>
      <div class="sms-demo" data-sms-demo ${pending.sms_debug_code ? "" : "hidden"}>Демо-режим: код <b data-sms-demo-code>${escapeHtml(pending.sms_debug_code || "")}</b></div>
      <input class="sms-input" data-sms-code inputmode="numeric" autocomplete="one-time-code" maxlength="6" placeholder="6-значный код из SMS" />
      <button type="button" class="resend-code" data-resend>Отправить код ещё раз</button>
    </div>`
    : "";
  message.innerHTML = `<div class="message-avatar">✦</div><div><span class="message-time">только что</span><div class="pending-card"><strong>Платёж подготовлен</strong><dl><div><dt>Получатель</dt><dd>${escapeHtml(draft.counterparty.name)}</dd></div><div><dt>Сумма</dt><dd>${money(draft.amount)}</dd></div><div><dt>Назначение</dt><dd>${escapeHtml(draft.purpose)}</dd></div><div><dt>Остаток после</dt><dd>${money(draft.balance_after)}</dd></div></dl>${sms}<div class="pending-actions"><button class="reject" data-confirm="false">Отменить</button><button class="approve" data-confirm="true">Подтвердить</button></div></div></div>`;
  $("#chatMessages").append(message);
  state.pendingEl = message;
  message
    .querySelectorAll("[data-confirm]")
    .forEach((button) =>
      button.addEventListener("click", () =>
        confirmPayment(button.dataset.confirm === "true", message),
      ),
    );
  message
    .querySelector("[data-resend]")
    ?.addEventListener("click", () => resendSms(message));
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
    appendMessage("assistant", data.message, data.steps, data.explanation);
    if (data.resolved_action) {
      // «нет» или SMS-код напечатаны в чате
      const resolvedStatus = data.resolved_action.status;
      if (
        ["confirmed", "cancelled", "expired", "failed"].includes(resolvedStatus)
      ) {
        if (state.pendingEl) state.pendingEl.remove();
        state.pendingEl = null;
        state.pending = null;
      }
      if (resolvedStatus === "confirmed")
        toast("Платёж успешно проведён", "success");
      else if (resolvedStatus === "cancelled") toast("Платёж отменён");
      else toast(data.resolved_action.message);
    }
    if (data.pending_action) showPending(data.pending_action);
    if (data.status === "answer" || data.status === "error") loadDashboard();
  } catch (error) {
    typing.remove();
    if (error.status === 401) {
      closeAssistant();
      showAuth(true);
    } else
      appendMessage(
        "assistant",
        error.message || "Не удалось связаться с банковским сервисом.",
      );
  }
}
async function confirmPayment(confirm, element) {
  if (!state.pending) return;
  const codeInput = element.querySelector("[data-sms-code]");
  const code = codeInput ? codeInput.value.trim() : "";
  if (confirm && state.pending.sms_required && !/^\d{6}$/.test(code)) {
    toast("Введите 6-значный код из SMS");
    codeInput?.focus();
    return;
  }
  try {
    const result = await api("/confirm-action", {
      method: "POST",
      body: JSON.stringify({
        action_id: state.pending.action_id,
        confirm,
        code: confirm ? code : null,
      }),
    });
    // Первый клик только подтверждает показанный черновик и запускает SMS.
    // Платёж ещё не отправлен: обновляем карточку, чтобы пользователь ввёл код.
    if (confirm && result.status === "awaiting_sms") {
      state.pending = {
        ...state.pending,
        sms_required: true,
        phone_masked: result.phone_masked || state.pending.phone_masked,
        sms_debug_code: result.sms_debug_code || null,
        sms_attempts_left: result.sms_attempts_left,
      };
      showPending(state.pending);
      appendMessage("assistant", result.message);
      return;
    }
    if (
      confirm &&
      (result.status === "invalid_code" || result.status === "awaiting_sms")
    ) {
      toast(result.message);
      if (codeInput) {
        codeInput.value = "";
        codeInput.focus();
      }
      return;
    }
    if (confirm && result.status !== "confirmed") {
      toast(result.message);
      if (["cancelled", "expired", "failed"].includes(result.status)) {
        element.innerHTML = `<div class="message-avatar">✦</div><div><span class="message-time">только что</span><p>${escapeHtml(result.message)}</p></div>`;
        state.pending = null;
        state.pendingEl = null;
      }
      return;
    }
    element.innerHTML = `<div class="message-avatar">✦</div><div><span class="message-time">только что</span><p>${escapeHtml(result.message)}</p></div>`;
    state.pending = null;
    state.pendingEl = null;
    toast(
      confirm ? "Платёж успешно проведён" : "Платёж отменён",
      confirm ? "success" : "",
    );
    loadDashboard();
  } catch (error) {
    toast(error.message || "Не удалось подтвердить операцию");
  }
}
async function resendSms(element) {
  if (!state.pending) return;
  const button = element.querySelector("[data-resend]");
  if (button) button.disabled = true;
  try {
    const result = await api("/confirm-action/resend", {
      method: "POST",
      body: JSON.stringify({ action_id: state.pending.action_id }),
    });
    toast(result.message);
    if (result.sms_debug_code) {
      state.pending.sms_debug_code = result.sms_debug_code;
      const demo = element.querySelector("[data-sms-demo]");
      const code = element.querySelector("[data-sms-demo-code]");
      if (demo) demo.hidden = false;
      if (code) code.textContent = result.sms_debug_code;
    }
    if (result.phone_masked) {
      const phone = element.querySelector("[data-sms-phone]");
      if (phone) phone.textContent = result.phone_masked;
    }
  } catch (error) {
    toast(error.message || "Не удалось отправить SMS повторно");
  } finally {
    if (button) button.disabled = false;
  }
}
function openSettings() {
  $("#settingsThemeText").textContent = document.body.classList.contains("dark")
    ? "Светлая тема"
    : "Тёмная тема";
  $("#settingsModal").classList.add("open");
}
function toggleTheme() {
  document.body.classList.toggle("dark");
  localStorage.setItem(
    "talk2bank-theme",
    document.body.classList.contains("dark") ? "dark" : "light",
  );
  $("#settingsThemeText").textContent = document.body.classList.contains("dark")
    ? "Светлая тема"
    : "Тёмная тема";
}
function openPalette() {
  $("#commandPalette").classList.add("open");
  $("#paletteInput").value = "";
  renderSearchResults("");
  setTimeout(() => $("#paletteInput").focus(), 100);
}
function closePalette() {
  $("#commandPalette").classList.remove("open");
}
const searchSections = [
  {
    id: "balance",
    icon: "BYN",
    title: "Баланс",
    description: "Доступный баланс счёта",
    keywords: "баланс деньги счёт остаток",
  },
  {
    id: "transactions",
    icon: "↗",
    title: "Операции",
    description: "Все поступления и расходы",
    keywords: "операции платежи расходы поступления транзакции",
  },
  {
    id: "analytics",
    icon: "◒",
    title: "Аналитика",
    description: "Движение средств и категории расходов",
    keywords: "аналитика график категории динамика",
  },
  {
    id: "assistant",
    icon: "✦",
    title: "AI-ассистент",
    description: "Задать вопрос финансовому ассистенту",
    keywords: "ассистент чат вопрос помощь",
  },
  {
    id: "settings",
    icon: "⚙",
    title: "Настройки",
    description: "Профиль, тема и сессия",
    keywords: "настройки профиль тема аккаунт",
  },
  {
    id: "activity",
    icon: "◌",
    title: "Журнал событий",
    description: "История действий в аккаунте",
    keywords: "журнал события история действия",
  },
];
function searchSectionMatches(query) {
  const normalizedQuery = query.trim().toLowerCase();
  return searchSections.filter(
    (section) =>
      !normalizedQuery ||
      `${section.title} ${section.description} ${section.keywords}`
        .toLowerCase()
        .includes(normalizedQuery),
  );
}
function openSearchSection(id) {
  closePalette();
  if (id === "settings") {
    openSettings();
    return;
  }
  if (id === "activity") {
    openActivityLog();
    return;
  }
  if (id === "assistant") {
    openAssistant();
    return;
  }
  document
    .getElementById(id)
    ?.scrollIntoView({ behavior: "smooth", block: "start" });
}
function renderSearchResults(query) {
  const items = $("#paletteItems");
  const normalizedQuery = query.trim().toLowerCase();
  const sections = searchSectionMatches(query);
  const results = normalizedQuery
    ? state.transactions
        .filter((transaction) =>
          `${transaction.counterparty_name} ${transaction.purpose} ${transaction.category} ${transaction.amount} ${transaction.date} ${transaction.tx_id}`
            .toLowerCase()
            .includes(normalizedQuery),
        )
        .slice(0, 7)
    : [];
  const sectionMarkup = sections.length
    ? `<div class="search-hint">Разделы и действия</div>${sections.map((section) => `<button class="search-result search-section-result" data-search-section="${section.id}"><span>${section.icon}</span><div><strong>${escapeHtml(section.title)}</strong><small>${escapeHtml(section.description)}</small></div></button>`).join("")}`
    : "";
  const transactionMarkup = results.length
    ? `<div class="search-hint">Найденные операции</div>${results.map((transaction) => `<button class="search-result" data-search-tx="${escapeHtml(transaction.tx_id)}"><span>${Number(transaction.amount) > 0 ? "↗" : "↘"}</span><div><strong>${escapeHtml(transaction.counterparty_name)}</strong><small>${escapeHtml(transaction.purpose)} · ${money(transaction.amount)}</small></div></button>`).join("")}`
    : "";
  items.innerHTML =
    sectionMarkup + transactionMarkup ||
    '<div class="empty-state">Ничего не найдено</div>';
  $$(".search-section-result").forEach((button) =>
    button.addEventListener("click", () =>
      openSearchSection(button.dataset.searchSection),
    ),
  );
  $$(".search-result[data-search-tx]").forEach((button) =>
    button.addEventListener("click", () => {
      const transaction = state.transactions.find(
        (item) => item.tx_id === button.dataset.searchTx,
      );
      closePalette();
      focusTransaction(transaction?.tx_id);
      if (transaction)
        toast(
          `${transaction.counterparty_name}: ${money(transaction.amount)}`,
          "success",
        );
    }),
  );
}
function focusTransaction(transactionId) {
  state.filter = "all";
  state.showAllTransactions = true;
  renderTransactions();
  const row = [...document.querySelectorAll(".transaction-row")].find(
    (item) => item.dataset.txId === transactionId,
  );
  if (!row) return;
  row.scrollIntoView({ behavior: "smooth", block: "center" });
  row.classList.add("transaction-highlight");
  setTimeout(() => row.classList.remove("transaction-highlight"), 2200);
}
async function toggleAllTransactions() {
  const button = $("#loadMore");
  if (!button || button.disabled) return;
  if (state.showAllTransactions) {
    state.showAllTransactions = false;
    renderTransactions();
    $("#transactions").scrollIntoView({ behavior: "smooth", block: "start" });
    return;
  }
  button.disabled = true;
  button.textContent = "Загрузка операций...";
  try {
    const data = await api("/transactions?limit=1000");
    state.transactions = data.transactions || [];
    state.transactionCount = Number(data.count || state.transactions.length);
    state.showAllTransactions = true;
    renderTransactions();
    $("#transactions").scrollIntoView({ behavior: "smooth", block: "start" });
    toast(`Показаны все операции: ${state.transactionCount}`, "success");
  } catch (error) {
    button.disabled = false;
    renderTransactions();
    toast(error.message || "Не удалось загрузить все операции");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  if (localStorage.getItem("talk2bank-theme") === "dark")
    document.body.classList.add("dark");
  $$(".auth-tab").forEach((button) =>
    button.addEventListener("click", () => setAuthTab(button.dataset.authTab)),
  );
  $("#loginForm").addEventListener("submit", submitLogin);
  $("#registerForm").addEventListener("submit", submitRegister);
  $$(".password-toggle").forEach((button) =>
    button.addEventListener("click", () => {
      const input = button.previousElementSibling;
      input.type = input.type === "password" ? "text" : "password";
      button.textContent = input.type === "password" ? "Показать" : "Скрыть";
    }),
  );
  $("#openAssistant").addEventListener("click", openAssistant);
  $("#closeAssistant").addEventListener("click", closeAssistant);
  $("#drawerBackdrop").addEventListener("click", closeAssistant);
  $("#chatForm").addEventListener("submit", (event) => {
    event.preventDefault();
    sendPrompt($("#chatInput").value);
  });
  $("#themeToggle").addEventListener("click", toggleTheme);
  $("#newPaymentBtn").addEventListener("click", () =>
    sendPrompt("Подготовь черновик нового платежа"),
  );
  $("#mobileMenu").addEventListener("click", () =>
    $("#sidebar").classList.toggle("open"),
  );
  $("#searchTrigger").addEventListener("click", openPalette);
  $("#notificationBtn").addEventListener("click", () =>
    toast("Новых уведомлений нет"),
  );
  $("#topAvatar").addEventListener("click", openSettings);
  $("#loadMore").addEventListener("click", toggleAllTransactions);
  $$(".suggestions button, .chat-suggestions button").forEach((button) =>
    button.addEventListener("click", () => sendPrompt(button.dataset.prompt)),
  );
  $$(".filter-btn").forEach((button) =>
    button.addEventListener("click", () => {
      $$(".filter-btn").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      state.filter = button.dataset.filter;
      state.showAllTransactions = false;
      renderTransactions();
    }),
  );
  $$("[data-scroll]").forEach((button) =>
    button.addEventListener("click", () =>
      document
        .getElementById(button.dataset.scroll)
        ?.scrollIntoView({ behavior: "smooth" }),
    ),
  );
  $$("[data-settings]").forEach((button) =>
    button.addEventListener("click", (event) => {
      event.preventDefault();
      openSettings();
    }),
  );
  $("#closeSettings")?.addEventListener("click", () =>
    $("#settingsModal").classList.remove("open"),
  );
  $(".settings-backdrop")?.addEventListener("click", () =>
    $("#settingsModal").classList.remove("open"),
  );
  $("#settingsTheme").addEventListener("click", toggleTheme);
  $("#savePhoneBtn")?.addEventListener("click", savePhone);
  $("#testTopUpBtn")?.addEventListener("click", topUpTestBalance);
  $("#logoutBtn").addEventListener("click", logout);
  $("#analyticsPeriod").addEventListener("change", async (event) => {
    try {
      renderAnalytics(await api(`/analytics?days=${event.target.value}`));
    } catch {
      toast("Не удалось обновить аналитику");
    }
  });
  $("#openActivityLog").addEventListener("click", openActivityLog);
  $("#closeActivityLog").addEventListener("click", () =>
    $("#activityModal").classList.remove("open"),
  );
  $(".activity-backdrop").addEventListener("click", () =>
    $("#activityModal").classList.remove("open"),
  );
  $$(".log-filter").forEach((button) =>
    button.addEventListener("click", () => {
      $$(".log-filter").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      renderEventLog(button.dataset.logFilter);
    }),
  );
  $(".palette-backdrop").addEventListener("click", closePalette);
  $("#paletteInput").addEventListener("input", (event) =>
    renderSearchResults(event.target.value),
  );
  const consent =
    localStorage.getItem("talk2bank-cookie-consent") ||
    document.cookie.includes("talk2bank_cookie_consent=");
  if (!consent) $("#cookieConsent").hidden = false;
  const saveCookieChoice = (choice) => {
    localStorage.setItem("talk2bank-cookie-consent", choice);
    document.cookie = `talk2bank_cookie_consent=${choice}; Max-Age=31536000; Path=/; SameSite=Lax`;
    $("#cookieConsent").hidden = true;
  };
  $("#acceptCookies").addEventListener("click", () => {
    saveCookieChoice("all");
    toast("Cookie разрешены", "success");
  });
  $("#essentialCookies").addEventListener("click", () => {
    saveCookieChoice("essential");
    toast("Сохранены только необходимые cookie");
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closePalette();
      closeAssistant();
      $("#settingsModal").classList.remove("open");
    }
  });
  checkAuth();
});
