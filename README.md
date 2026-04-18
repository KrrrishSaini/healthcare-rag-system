# Healthcare RAG System

Healthcare domain RAG project with configurable chunking, embeddings, vector stores, retrieval, evaluation, and a Gradio UI.

## Project Modes

- Local full system (`app.py`): full pipeline with open-source models.
- Vercel showcase (`index.html` + `api/query.js`): lightweight retrieval demo optimized for fast portfolio deployment.

## Run Locally (Full App)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
./start.sh
```

Open `http://localhost:7860`.

## Deploy on Vercel (Showcase)

This repository includes:
- `index.html` portfolio UI
- `/api/query` serverless endpoint that retrieves from `data/sample_docs/*.txt`

Deploy:

```bash
npm i -g vercel
vercel
vercel --prod
```

## Notes

- Vercel deployment is a portfolio demo path designed for fast cold starts.
- Full Gradio + local-LLM workflow remains available for local runs.

## Links

- GitHub: https://github.com/KrrrishSaini/healthcare-rag-system
- Live (Vercel alias): https://ragsystem-beta.vercel.app
