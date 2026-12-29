FROM python:3.11-slim
WORKDIR /app
COPY ml-service/requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 \
    && pip install --no-cache-dir -r requirements.txt
COPY ml-service/app ./app
COPY ml/__init__.py ml/model.py ml/check_dataset.py ml/extract_landmarks.py ml/validate_manifest.py ./ml/
COPY ml/vocab/v1.json ./ml/vocab/
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-proxy-headers"]
