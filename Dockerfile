FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m retain && mkdir /state && chown retain /state
COPY apps apps
COPY src src
COPY data/customers.csv data/model.json data/
COPY evals/*.json evals/
USER retain
ENV RETAIN_DB=/state/retain.db
CMD ["uvicorn","apps.api.main:app","--host","0.0.0.0","--port","8000"]
