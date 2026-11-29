# OPS-06 acceptance gate
## Public contract
Run the "PulmoSIMU live deployment acceptance" Actions workflow. It checks
the actual canonical frontend, public HTTPS capabilities, expected origin CORS,
model manifest digest, storage, benchmark, denied foreign-origin preflight
and denied unauthenticated case reads. No credentials or patient data are sent.
The workflow is also triggered when its own code changes. A green run is
required before enabling research access. The workflow validates HTTP headers;
a manual browser check remains necessary for actual browser execution.

## First research account
Use the existing Supabase project jcspwnszghckrsfguvcl, Authentication > Users.
Create/invite the intended research user using their own email and secure
credential setup. Do not put passwords, JWTs or user IDs into source control.
After email confirmation, verify the intended account and configure only its
UUID in Railway PULMO_RESEARCH_USER_IDS. Keep PULMO_RESEARCH_INGESTION=0
until the public contract passes. Do not enable model processing until
offline isolation and inference benchmark are proven.

## Real CT acceptance
Use a separately approved, de-identified reference chest CT with known HU and
physical coordinate metadata. Submit through the hosted workstation, not this
repository. Check case receipt and SHA-256, normalized volume, physical frame,
model manifest identity, airway mask, topology, surface and numerical domain
quality; do not infer anatomical correctness from a successful HTTP response.
Record duration, peak memory and disk usage. Verify a second case is isolated
and a redeploy retains the first case. Any missing or blocked stage must be
reported as such, not replaced with a synthetic result. Clinical navigation
remains disabled. Real-data inference and account authorization are not yet
verified.
