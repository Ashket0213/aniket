These pages are served by the FastAPI backend at http://127.0.0.1:8000.

Do not open them with VS Code Live Server: the UI calls same-origin API routes
(/legal/query, /documents/analyze, /lawyers, /consultations, /evaluation/data).

Start the app from the repository root:

    python -m backend.main

Then open http://127.0.0.1:8000.
