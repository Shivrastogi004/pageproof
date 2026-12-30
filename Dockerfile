FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY pageproof pageproof
RUN pip install --no-cache-dir . && python -m pageproof.download
COPY data data
COPY public public
COPY evals evals
RUN useradd -m app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/api/about')"
CMD ["python", "-m", "uvicorn", "pageproof.api:app", "--host", "0.0.0.0", "--port", "8000"]
