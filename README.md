# 🧠 TriConsensus AI

**Fail-safe multi-agent crypto research system**

[![Status](https://img.shields.io/badge/status-active%20development-166534)](https://github.com/mohamedewis112/TriConsensus-AI/tree/feat/v1-foundation)
[![Scope](https://img.shields.io/badge/scope-paper%20trading%20only-B91C1C)](#-safety-first)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-000000?logo=nextdotjs&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-3FCF8E?logo=supabase&logoColor=white)

> **Current scope:** paper trading / dry-run only. Live trading is intentionally disabled.

---

## 📂 Where the code is

`main` is kept minimal until a tested V1 is ready. **Active development lives on [`feat/v1-foundation`](https://github.com/mohamedewis112/TriConsensus-AI/tree/feat/v1-foundation).**

---

## 🔁 Decision path

```text
Bybit public market data
   → feature engine
   → ML evidence layer
   → Market Intelligence Agent
   → Trade Strategist Agent
   → Risk & Devil's Advocate Agent
   → full-consensus gate (all three must agree)
   → deterministic risk engine
   → simulated (paper) execution
   → immutable decision & trade audit trail
   → analytics dashboard + decision replay
```

Agents produce evidence and structured recommendations. **They never own risk limits, position sizing, or execution authority.**

---

## 🛡️ Safety first

Any uncertainty or subsystem failure resolves to **`NO_TRADE`**:

market API failure · stale data · malformed model output · provider outage · agent disagreement · veto · database failure · abnormal spread · unavailable risk engine

---

## 🔬 Research layer — CHRONOS

A research-only layer (no execution authority) that models market participants — momentum funds, market makers, arbitrageurs, options dealers, liquidation engines, whales and retail — and how they react, instead of asking one model for a direct price forecast.

---

## 🛠️ Stack

Python · FastAPI · Freqtrade · Next.js · Supabase · Vercel

---

## 👤 Author

**Mohamed Mahmoud Ewis** — [GitHub profile](https://github.com/mohamedewis112)
