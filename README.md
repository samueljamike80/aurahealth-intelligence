# AURAHEALTH INTELLIGENCE — MVP

Hackathon-ready Streamlit app: healthcare analytics dashboard, ML capacity
forecasting, resource-pressure scoring, optional Ollama (Gemma 3 4B) assistant.

> ⚠️ All performance & workforce measurements are **synthetic / simulated**.
> Never present them as real national statistics.

## Data

Place the six files in `datasets/raw/` (fallback: `datasets/`):

```text
country.csv  date.csv  health_system.csv
fact_health_performance.csv  workforce.csv  DATA_DICTIONARY.md
```

## Run (Windows PowerShell, from project root)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## AI assistant (optional)

Install Ollama, pull Gemma 3 4B (`ollama pull gemma3:4b`), run `ollama serve`.
If Ollama is down, the dashboard still works — the AI tab shows a warning.

## Files

```text
app.py            # entire Streamlit UI (4 tabs)
src/data.py       # loading, validation, star-schema integration (cached)
src/analytics.py  # Ridge forecasting + pressure scoring (pure functions)
```
