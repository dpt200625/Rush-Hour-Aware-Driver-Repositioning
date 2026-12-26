# The map demo and the API in one image; `docker compose up` starts both.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONPATH=/app/src RUSHHOUR_DATA_ROOT=/data PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home app && install -d -o app /data

COPY demo/requirements.txt demo/requirements.txt
RUN grep -v "^-e" demo/requirements.txt > /tmp/packages.txt && pip install --no-cache-dir -r /tmp/packages.txt

COPY src src
COPY configs configs
COPY .streamlit .streamlit
COPY demo demo
USER app
ARG RUSHHOUR_BUNDLE_URL
RUN python -m rushhour.bundle
CMD ["streamlit", "run", "demo/app.py", "--server.address=0.0.0.0"]
