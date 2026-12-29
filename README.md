# agentic

## Ollama setup

Install Ollama, then install the Python dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Start Ollama before running `agentic.py`. The script uses `llama3.2:3b` by default
and connects to `http://localhost:11434`.

Override the model or server URL with `OLLAMA_MODEL` and `OLLAMA_HOST` in the
environment (or in a `.env` file):

```env
OLLAMA_MODEL=llama3.2:3b
OLLAMA_HOST=http://localhost:11434
```
