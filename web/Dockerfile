# The BeyondRAG fact sheets. Self-contained: no database, search engine or model.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir fastapi==0.165.2 uvicorn==0.55.0 markdown==3.11.4
WORKDIR /app
COPY web ./web
ENV WEB_PORT=8094 README_PATH=/app/README.md
EXPOSE 8094
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fsS http://localhost:8094/api/health || exit 1
CMD ["python", "-m", "web"]
