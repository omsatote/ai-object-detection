# E.V

E.V is a Streamlit chat assistant for writing, document questions, explanations, planning, and brainstorming.

## Run locally

From this directory in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Gemini API key to `.env`, then start the app:

```powershell
streamlit run app.py
```

The document uploader accepts PDF, DOCX, TXT, and Markdown files up to 10 MB. File contents are sent to Gemini when you ask a question about them.
