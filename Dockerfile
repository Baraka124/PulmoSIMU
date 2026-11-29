FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8001 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt requirements-reconstruction.txt requirements-registration.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt -r requirements-registration.txt && python -m pip check
COPY server.py pipeline.py synthetic.py hosted_runtime.py hosted_cases.py test_hosted_cases.py hosted_workflow.py hosted_normalize.py test_hosted_workflow.py hosted_anatomy.py hosted_anatomy_runner.py test_hosted_anatomy.py hosted_physiology.py hosted_experiments.py test_hosted_experiments.py hosted_storage.py ./
COPY experimental/anatomy/*.py ./experimental/anatomy/
RUN groupadd --gid 10001 pulmo && useradd --create-home --uid 10001 --gid 10001 pulmo && mkdir /app/pneumovr_jobs && chown pulmo:pulmo /app/pneumovr_jobs
USER pulmo
RUN python -m unittest -v test_hosted_cases test_hosted_workflow test_hosted_anatomy test_hosted_experiments && python hosted_runtime.py && python -c "from server import app; assert app is not None"
USER root
CMD ["python","hosted_storage.py"]
