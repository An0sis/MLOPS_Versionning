FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY ./src ./src
COPY ./mlruns ./mlruns
COPY ./mlartifacts ./mlartifacts

EXPOSE 8000

CMD ["sh", "-c", "cd src; fastapi dev app.py --host 0.0.0.0 --port 8000"]
