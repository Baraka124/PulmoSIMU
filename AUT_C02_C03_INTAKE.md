# AUT-C02/C03 — gated research intake and persistent receipts

Existing PulmoSIMU service only. No new service, no LUNGx merge.

POST /v1/cases accepts raw application/octet-stream, a valid Supabase user
access token, exact Content-Length (1–256 MiB), and
X-Pulmo-Research-Attestation: deidentified-research-only.
Only allowlisted non-anonymous users can access these routes. A successful
receipt is RECEIVED_UNVALIDATED: header recognition is NOT full image validation,
deidentification, segmentation, or a clinical result. NIfTI, gzip NIfTI and
DICOM ZIP are candidates; compressed contents are not expanded here.

GET /v1/cases lists only the authenticated owner's receipts.
GET /v1/cases/{uuid} reads one owner-scoped receipt, with 404 for other owners.
There is no raw-file download or execution route. Each case has a new UUID,
source bytes, SHA-256 receipt, and a private owner namespace. Original filenames
are not stored. The source is immutable through this API. Partial uploads are
removed on normal failure. Atomic directory rename and fsync are used for
publication. A process crash can leave hidden .partial directories; operator
inspection and cleanup are required before reuse. Single shared-volume lock,
120-second body deadline, 256 MiB per input, 2 GiB and 100-case limits.
The previous normalization engine remains unchanged and unconnected.

## Deployment gates (disabled by default)

PULMO_RESEARCH_INGESTION=1 (only after approved research test environment)
PULMO_AUTH_URL=https://<project-ref>.supabase.co
PULMO_AUTH_PUBLIC_KEY=<publishable or legacy anon key; never service role>
PULMO_RESEARCH_USER_IDS=<comma-separated approved Supabase user UUIDs>
PULMO_CASE_MOUNT=<absolute actual dedicated mounted volume root>

The volume must be writable by runtime UID 10001 and its pulmo-cases-v1
directory must be owned by that UID with no group/other permissions.
No filesystem fallback. A shared Supabase project is not authorization by itself;
the explicit user allowlist is required. Auth service failure rejects access.
Set ALLOWED_ORIGIN to the exact workstation origin. No real patient data should
be submitted before governance, backups, retention/purge, audit, storage
encryption, and end-to-end live verification are settled. No user-facing
deletion or lifecycle worker yet. Research receipt testing uses invented
headers only. Future AUT-C04 must validate/decode candidates in a separate
bounded worker and bind results to the receipt hash before dispatch.
