"""Streamlit-интерфейс. Запуск: streamlit run app.py"""
import os
import uuid

import httpx
import streamlit as st

API = os.getenv("BACKEND_URL", "http://localhost:8000")
st.set_page_config(page_title="AI-агент для ИП", page_icon="🏦", layout="wide")

ss = st.session_state
ss.setdefault("sid", uuid.uuid4().hex)
ss.setdefault("messages", [])
ss.setdefault("pending", None)


def api(method: str, path: str, **kw) -> dict | list | None:
    try:
        r = httpx.request(method, f"{API}{path}", timeout=120, **kw)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        st.error(f"Backend недоступен или вернул ошибку: {e}")
        return None


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Сервис")
    if st.button("Проверить модели"):
        st.json(api("GET", "/health", params={"deep": True}) or {})
    if st.button("Новая сессия"):
        ss.update(sid=uuid.uuid4().hex, messages=[], pending=None)
        st.rerun()
    st.subheader("Структурированные логи")
    only_me = st.checkbox("Только эта сессия", True)
    if st.button("Обновить логи"):
        logs = api("GET", "/logs", params={"limit": 40, **({"session_id": ss.sid} if only_me else {})})
        st.json(logs or [], expanded=False)

st.title("🏦 AI-агент для управления бизнес-банком")
st.caption("Примеры: «Покажи баланс» · «Платежи ООО Альфа за последние 2 месяца» · "
           "«Оплати Альфе 1 250 BYN за товары» · «Сколько ушло на логистику?»")


def render(m: dict) -> None:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps"):
            with st.expander(f"Цепочка шагов агента ({len(m['steps'])})"):
                for s in m["steps"]:
                    icon = "✅" if s["ok"] else "⚠️"
                    st.markdown(f"{icon} **{s['index']}. {s['title']}**" + (f" · _{s['model']}_" if s.get("model") else ""))
                    if s["detail"]:
                        st.code(str(s["detail"]), language="json")
        if m.get("explanation"):
            with st.expander("Объяснение решения"):
                st.markdown(m["explanation"])


for m in ss.messages:
    render(m)

# ---------------- блок подтверждения платежа ----------------
if ss.pending:
    d = ss.pending["draft"]
    with st.container(border=True):
        st.subheader("Подтверждение платежа")
        c1, c2, c3 = st.columns(3)
        c1.metric("Получатель", d["counterparty"]["name"])
        c2.metric("Сумма", f"{float(d['amount']):,.2f} BYN")
        c3.metric("Остаток после", f"{float(d['balance_after']):,.2f} BYN")
        st.write(f"**Назначение:** {d['purpose']}")
        sms_required = ss.pending.get("sms_required", True)
        sms_code = ""
        if sms_required:
            st.caption(f"Код подтверждения отправлен на {ss.pending.get('phone_masked') or 'ваш номер'}")
            if ss.pending.get("sms_debug_code"):
                st.info(f"Демо-режим: реальная SMS-отправка отключена. Код: {ss.pending['sms_debug_code']}")
            sms_code = st.text_input("Код из SMS", max_chars=6, placeholder="6 цифр",
                                     key=f"sms-{ss.pending['action_id']}")
        ok_col, no_col, _ = st.columns([1, 1, 4])
        for col, label, flag in ((ok_col, "✅ Подтвердить", True), (no_col, "❌ Отменить", False)):
            if col.button(label, key=f"{label}-{ss.pending['action_id']}"):
                if flag and sms_required and not sms_code.strip():
                    st.error("Введите код из SMS")
                else:
                    res = api("POST", "/confirm-action", json={
                        "action_id": ss.pending["action_id"], "confirm": flag,
                        "code": sms_code.strip() if flag else None,
                    })
                    if res:
                        ss.messages.append({"role": "assistant", "content": res["message"]})
                        if res.get("status") == "awaiting_sms":
                            ss.pending["sms_required"] = True
                            ss.pending["phone_masked"] = res.get("phone_masked") or ss.pending.get("phone_masked")
                            ss.pending["sms_debug_code"] = res.get("sms_debug_code")
                        if res["status"] in ("confirmed", "cancelled", "failed", "expired") or not flag:
                            ss.pending = None
                        st.rerun()

# ---------------- ввод ----------------
if prompt := st.chat_input("Напишите запрос…", disabled=bool(ss.pending)):
    ss.messages.append({"role": "user", "content": prompt})
    with st.spinner("Агент работает…"):
        data = api("POST", "/chat", json={"session_id": ss.sid, "message": prompt})
    if data:
        ss.messages.append({"role": "assistant", "content": data["message"],
                            "steps": data["steps"], "explanation": data["explanation"]})
        ss.pending = data["pending_action"] if data["status"] == "needs_confirmation" else None
    st.rerun()
