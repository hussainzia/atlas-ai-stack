# Working rules for this repository

These rules apply to every change, whoever (or whatever) makes it, including AI coding assistants.
The idea: an assistant can write the code, but the owner is responsible for the system.

## Always

- **Secrets:** never commit passwords, WiFi credentials, API keys, tokens or private keys. Read them from environment variables or a git-ignored file (for example `.env` or `secrets.h`) and commit only an example file with placeholders.
- **Review first:** make changes on a branch and open a pull request. Never push straight to `main`.
- **Test:** run the existing tests (or compile the sketch) before saying a change is done, and add a test for any bug you fix.
- **Dependencies:** add only well-known packages, and keep them up to date (Dependabot is set up for this).
- **Inputs:** treat everything from users, the network, serial ports and sensors as untrusted; validate it.

## Checklist for this project (a networked service)

Go through this list for every change that touches the server, API or deployment:

| Area | What to check |
|---|---|
| Authentication | Every endpoint that reads or changes data needs a key or login. Compare keys in constant time. |
| Secrets | No real key in code, config or Docker files. Use env vars. |
| Encryption | Anything beyond `localhost` goes over HTTPS/TLS (put a reverse proxy in front). |
| Networking | Bind to `127.0.0.1` unless the service must be reachable from other machines. Keep CORS to known origins. |
| Databases | Parameterised queries only. Back up anything that matters. |
| Security | Validate input sizes and types; rate-limit public endpoints. |
| Testing | Unit tests for logic, one test per bug fix; CI must pass. |
| Load testing | Before real users, measure requests per second and memory under load. |
| Scaling | Keep state out of process memory if you want more than one instance. |
| Monitoring | Health endpoint, logs without secrets, metrics for errors and latency. |
| Deployment | Pin versions (no `:latest` in production), run containers as a non-root user. |
| Disaster recovery | Know how to restore data and roll back a bad release. |
| System design | Write down the main parts and how data flows between them in the README. |
