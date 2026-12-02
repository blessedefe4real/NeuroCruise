# NeuroCruise dashboard + toolkit (CPU-only)
#   docker build -t neurocruise .
#   docker run -p 8501:8501 neurocruise                 # dashboard on http://localhost:8501
#   docker run neurocruise pytest -q                     # run the test suite
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY neurocruise ./neurocruise
RUN pip install -e ".[ml,app,dev]"
COPY . .

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true"]
