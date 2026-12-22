FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    CASCADE_LAZY_STAGE2=1 \
    CASCADE_TAU_LOW=0.02 \
    CASCADE_TAU_HIGH=0.65 \
    CASCADE_TAU_STAGE2=0.50 \
    CASCADE_MICRO_GATE=1 \
    CASCADE_FP_MITIGATIONS=1

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    onnxruntime==1.19.2 \
    sqlglot==25.29.0 \
    fastapi==0.115.5 \
    uvicorn==0.32.1 \
    pydantic==2.9.2 \
    psycopg2-binary==2.9.10 \
    pymysql==1.1.1 \
    cryptography==43.0.3

COPY 02_models_colab/src/ast_gnn/feature_extractor_stage2.py /app/02_models_colab/src/ast_gnn/feature_extractor_stage2.py
COPY 02_models_colab/src/cascade_router/cascade_production_engine_v4.py /app/02_models_colab/src/cascade_router/cascade_production_engine_v4.py
COPY 02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx /app/02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx
COPY 02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx /app/02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx
COPY 02_models_colab/exported_onnx/router_thresholds.json /app/02_models_colab/exported_onnx/router_thresholds.json
COPY 03_cloud_testbed/cascade_sql_proxy/app/cloudrun_server_v4.py /app/03_cloud_testbed/cascade_sql_proxy/app/cloudrun_server_v4.py

EXPOSE 8080

CMD ["sh", "-c", "uvicorn cloudrun_server_v4:app --app-dir /app/03_cloud_testbed/cascade_sql_proxy/app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --no-access-log --log-level warning"]