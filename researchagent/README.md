# Research Agent

A notebook-based CrewAI example that plans, writes, and edits an article using a team of agents. The workflow is in [`agent.ipynb`](./agent.ipynb).

## Requirements

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/)
- Ollama running locally with the `qwen2.5-coder:1.5b` model available

Install the project dependencies from this directory:

```bash
uv sync
```

Open `agent.ipynb` in a Jupyter-compatible editor and select the project environment as its kernel. The notebook also uses a web-search tool; follow its setup instructions if your environment requires credentials for search.
