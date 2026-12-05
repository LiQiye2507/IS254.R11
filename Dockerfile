FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY 1.Data_collection/data/raw/assessments.csv 1.Data_collection/data/raw/studentRegistration.csv 1.Data_collection/data/raw/studentInfo.csv /app/1.Data_collection/data/raw/
COPY 2.Data_processing/scripts /app/2.Data_processing/scripts
COPY 2.Data_processing/data /app/2.Data_processing/data
COPY 4.Model_training/scripts /app/4.Model_training/scripts
COPY 4.Model_training/models /app/4.Model_training/models
COPY 4.Model_training/results /app/4.Model_training/results
COPY 5.DSS_system /app/5.DSS_system

EXPOSE 8000 8501

CMD ["uvicorn", "main:app", "--app-dir", "5.DSS_system/api", "--host", "0.0.0.0", "--port", "8000"]
