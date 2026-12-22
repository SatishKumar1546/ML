# Machine Learning Projects

A collection of machine-learning experiments and small applications, from classical data analysis to deep learning and local LLM workflows.

## Applications

- [Handwritten Digit Classifier](./cnn-digit-classifier/README.md) — Train and run a CNN that classifies uploaded handwritten digits.
- [Job Application Assistant](./Project/agent/README.md) — Extract candidate details with a Streamlit app and a local Ollama model.
- [Research Agent](./researchagent/README.md) — Explore a CrewAI workflow for planning, writing, and editing research articles.

## Notebook experiments

| Notebook | Topic |
| --- | --- |
| [Boruta feature selection](./notebooks/classical/boruta-feature-selection.ipynb) | Feature selection with Boruta |
| [K-means clustering](./notebooks/classical/k-means-clustering.ipynb) | Unsupervised clustering |
| [Handwritten digit CNN](./notebooks/deep-learning/handwritten-digit-cnn.ipynb) | CNN experiment using MNIST |
| [RNN text generation](./notebooks/deep-learning/text-generation-rnn.ipynb) | Character-level text generation |

Some experiment notebooks use local dataset or text-file paths. Update those paths for your environment before running the affected cells.

## Repository layout

```text
Project/agent/          Job Application Assistant
cnn-digit-classifier/   Handwritten Digit Classifier
notebooks/
  classical/            Feature selection and clustering
  deep-learning/        CNN and RNN experiments
researchagent/          CrewAI research workflow
```
