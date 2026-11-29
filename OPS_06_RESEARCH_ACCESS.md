# OPS-06 research intake activation
The existing production deployment 6e3c97a9-0354-4b89-9444-e3096acc0869
passed startup, model and storage checks; Railway proxy logs show a real
public browser GET /v1/capabilities with HTTP 200. The one confirmed
Supabase user is allowlisted in Railway. No credential is in Git.
Enable only PULMO_RESEARCH_INGESTION and PULMO_RESEARCH_NORMALIZATION for
the controlled de-identified reference-data test. Anatomy and physiology
remain off. The login control requires a positive capability response;
it now retries connectivity and capability changes instead of getting
stuck on the initial disabled state. Sign-in verifies access via the
owner-scoped case list. No direct CORS header inspection or real
authenticated request has been observed yet: the first browser login
and approved CT intake are acceptance tests, not completed experiments.
