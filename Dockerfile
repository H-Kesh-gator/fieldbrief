FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir . && useradd app && mkdir /data && chown app /data
USER app
ENV HOST=0.0.0.0 PORT=8000 FIELDBRIEF_DB=/data/fieldbrief.db
CMD ["python", "-m", "fieldbrief.web"]
