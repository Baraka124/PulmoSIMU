# AUT-C10 — integrated hosted computational case workspace
The existing launcher, source workbench File menu and study library link to
experimental/hosted-workstation.html. No new application, project or service.
The isolated page uses the same fixed Supabase origin and publishable key as
the shared study library, with an independent in-memory session. No external
scripts, arbitrary API URL entry or persisted credentials. Its checked-in
hosted-config.js intentionally has backendOrigin:null; the dedicated CSP
allows only the existing auth origin. To activate, verify the existing Railway
service endpoint, private volume and runtime SHA, then commit the exact
https://<service>.up.railway.app origin in config and the matching CSP.
Do not activate on a merely successful legacy deployment.

UI: case list, approved source upload, workflow polling, normalized CT
metadata, explicit hash-bound anatomy authorization, experiment configuration
and parent selection, derived asset catalogue, client-side SHA-256 verified
download, interactive branch graph and steady flow result table. JSON solver
parameters are explicit; no fabricated patient-specific defaults. Transient
and FEM binary fields are exportable but not visualized as interactive fields
yet. Hosted GLB is exportable, not yet integrated into the local CT viewer.
No original CT download; local and hosted states remain separate. Browser
authentication and upload are blocked until endpoint configuration. Page does
not use a shared browser token or put patient material in GitHub.

Before acceptance: verify CI, configure private mounted storage and approved
user allowlist, provision inference dependencies/weights under controlled
egress, confirm Railway deployment source SHA and resource budget, verify
Vercel exact revision, run a de-identified approved test input, confirm
negative auth/ownership tests and case restart, inspect generated geometry and
run a fully specified experiment. No live credentials or medical images have
been added by this commit. See AUT_C02_C03_INTAKE.md through AUT_C08_C09_PHYSIOLOGY.md.
