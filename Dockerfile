FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --require-hashes=false -r requirements.txt

COPY src ./src
COPY tests ./tests
COPY README.md SUBMISSION.md ./

RUN python -m unittest discover -s tests -v

EXPOSE 8080

CMD ["python", "-m", "yubi_pms.cli", "run"]
