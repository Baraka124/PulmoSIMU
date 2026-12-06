FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8001 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt requirements-reconstruction.txt requirements-registration.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt -r requirements-registration.txt && python -m pip check
COPY server.py pipeline.py synthetic.py hosted_runtime.py hosted_cases.py test_hosted_cases.py hosted_workflow.py hosted_normalize.py test_hosted_workflow.py hosted_anatomy.py hosted_anatomy_runner.py test_hosted_anatomy.py hosted_physiology.py hosted_experiments.py test_hosted_experiments.py hosted_storage.py hosted_model.py model_infer.py model_provision.py hosted_isolation.py hosted_preview.py test_hosted_preview.py hosted_release.py test_hosted_release.py hosted_regions.py hosted_coupled.py test_hosted_coupled.py hosted_science.py ./
COPY experimental/anatomy/*.py ./experimental/anatomy/
RUN groupadd --gid 10001 pulmo && useradd --create-home --uid 10001 --gid 10001 pulmo && mkdir /app/pneumovr_jobs && chown pulmo:pulmo /app/pneumovr_jobs
ARG PULMO_BUILD_MODEL=0
RUN if [ "$PULMO_BUILD_MODEL" = "1" ]; then \
      python -m venv /opt/pulmo-model/venv && \
      /opt/pulmo-model/venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu && \
      /opt/pulmo-model/venv/bin/pip install --no-cache-dir torch==2.7.1+cpu torchvision==0.22.1+cpu TotalSegmentator==2.13.0 nnunetv2==2.6.2 numpy==2.2.6 nibabel==5.3.2 SimpleITK==2.5.0 && \
      /opt/pulmo-model/venv/bin/pip check && \
      TOTALSEG_HOME_DIR=/opt/pulmo-model/weights /opt/pulmo-model/venv/bin/python /app/model_provision.py && \
      chmod -R a-w /opt/pulmo-model/weights /opt/pulmo-model/manifest.json; \
    elif [ "$PULMO_BUILD_MODEL" != "0" ]; then exit 1; fi
USER pulmo
RUN if [ "$PULMO_BUILD_MODEL" = "1" ]; then /opt/pulmo-model/venv/bin/python /app/model_infer.py --smoke; fi
RUN python -m unittest -v test_hosted_cases test_hosted_workflow test_hosted_anatomy test_hosted_experiments test_hosted_preview test_hosted_release test_hosted_coupled && python hosted_runtime.py && python -c "from server import app; assert app is not None"
USER root
CMD ["python","hosted_storage.py"]
