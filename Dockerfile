# Stage 1 builds the tables from the public reviews (names dropped, ids re-indexed).
FROM python:3.12-slim AS data
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY sql ./sql
RUN pip install . && python -m topbites.data && rm -rf data/raw

# Stage 2 serves the API (default) or the Streamlit app:
#   docker run -p 8000:8000 topbites
#   docker run -p 8501:8501 topbites streamlit run app/streamlit_app.py --server.address 0.0.0.0
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
LABEL org.opencontainers.image.source="https://github.com/swamilalit/TopBitesDiscoverer" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY sql ./sql
COPY app ./app
RUN pip install ".[serve,app]"
COPY --from=data /app/data ./data
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "topbites.api:app", "--host", "0.0.0.0", "--port", "8000"]
