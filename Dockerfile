FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 CHROMA_PATH=/data/chroma EMBEDDING_CACHE=/data/models
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY data ./data
COPY scripts ./scripts
RUN useradd --create-home shop && mkdir -p /data && chown -R shop /data /srv
USER shop
EXPOSE 8000
CMD ["sh", "-c", "python -m app.database.seed --if-empty && python -m app.rag.pipeline ingest && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
