# Job Application Assistant

A Streamlit app that collects candidate details from conversation or an uploaded resume, then creates a downloadable profile summary. The language model runs locally through Ollama.

## Run with Docker Compose

Install Docker Compose, then run these commands from this directory:

```bash
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501). The Compose setup starts Ollama and pulls the configured `qwen2.5:3b` model. The first startup can take a while while the model downloads.

## Configuration

The app reads these environment variables:

- `OLLAMA_BASE_URL` — Ollama server URL; defaults to `http://localhost:11434`.
- `OLLAMA_MODEL` — model name; defaults to `qwen2.5:3b`.

The app also supports running directly from Python. Install the dependencies in `pyproject.toml`, start Ollama with the selected model available, then run `streamlit run app.py`.
