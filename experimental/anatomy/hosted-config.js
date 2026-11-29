/* Deployment-owned allowlist. Keep null until the existing Railway service has
   a verified TLS endpoint, research storage, auth and acceptance checks.
   Update the matching CSP connect-src in hosted-workstation.html in the same commit.
   Never accept endpoint URLs from user input, query strings or local storage. */
globalThis.PulmoHostedConfig=Object.freeze({backendOrigin:null});
