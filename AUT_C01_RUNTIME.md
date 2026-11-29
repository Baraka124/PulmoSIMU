# AUT-C01 — Hosted scientific CPU runtime

The existing PulmoSIMU backend is the deployment target, with the repository
main branch and root Dockerfile. Do not create another service or merge with LUNGx.

The image installs the pinned reconstruction and registration dependencies and
copies Python engine modules only. The fixed analytical network benchmark runs
during image build and application startup. Startup fails if required workflow
imports or benchmark assertions fail. This is a runtime smoke test, not a
validation of each scientific solver.

## HTTP contract

- GET / — application liveness and runtime readiness.
- GET /v1/capabilities — workflow import status, dependency versions, fixed
  benchmark status and explicit disabled ingestion/dispatch flags.
- All other routes and methods return HTTP 503 PROCESSING_NOT_ENABLED.
- No public medical image upload, job scheduling or result retrieval is enabled.
- Legacy standalone algorithms remain in their own modules, but old
  unauthenticated HTTP upload and execution handlers have been removed.

## Acceptance

The hosted-runtime GitHub Actions workflow builds the image, starts its
non-root container, checks actual HTTP readiness and tests closed routes.
Check the Railway deployment's commit SHA and runtime logs before declaring
this version deployed; an older successful deployment is not acceptance.

## Next

AUT-C02 introduces authenticated bounded ingestion; storage and orchestration
follow separately. Do not expose a new public domain or accept medical files
until the relevant access and storage controls are implemented and verified.
