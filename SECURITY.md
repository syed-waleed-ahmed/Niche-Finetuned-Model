# Security policy

This page explains how to report a vulnerability, what is in scope, and which known risks
are accepted.

## Supported versions

| Version | Supported |
| --- | --- |
| 2.x | Yes: the `main` branch, and the container images built from it (`latest` and `sha-<commit>` on `ghcr.io`) |
| 1.x and older | No |

Fixes are made on `main` and deployed from there. There are no backports.

## Reporting a vulnerability

Please report it privately, with [GitHub's form for security
advisories](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model/security/advisories/new).
Do not describe a vulnerability in a public issue or pull request. If you cannot use the
form, open an issue with the title "Security contact request" and no technical details. The
maintainer then sets up a private channel.

A useful report has:

- the component (API service, edge Worker, web UI, container image, workflow) and the
  version or commit;
- the steps to reproduce it, or a proof of concept;
- what an attacker gains;
- a fix or mitigation, if you have one in mind.

Remove API keys, tokens and other credentials from the report and from attached logs.

### Rules for testing

- Test a local copy where you can: `fastapi-assistant serve`, or
  `docker compose up --build`.
- Do not run load tests, denial-of-service attempts or automated scanners against the live
  demo. It runs on small free tiers that other people use.
- Do not read, change or delete data that is not yours, and stop as soon as you have shown
  that the problem exists.

### What happens next

One person maintains this project, so these are goals and no guarantees:

| Step | Goal |
| --- | --- |
| Confirmation that the report arrived | 5 business days |
| First assessment and severity | 10 business days |
| Fix or mitigation, critical or high severity | 30 days after confirmation |
| Fix or mitigation, medium or low severity | 90 days after confirmation |

When the fix is deployed, a GitHub security advisory describes the problem. It names you as
the reporter unless you ask not to be named.

## Scope

In scope:

- the Python service in `src/fastapi_assistant/`, including the check of the model file
  against `model-release.json`;
- the edge Worker in `deploy/cloudflare-worker/` and the web UI in `web/`;
- the `Dockerfile` and the container images of this repository;
- the workflows in `.github/workflows/`, and the deployment files in `deploy/` and
  `scripts/`;
- the locked dependencies: `requirements/serve.txt` and the `package-lock.json` files.

Out of scope:

- wrong or invented answers of the model. They are a known limit ([model
  card](MODEL_CARD.md#limitations-and-risks)) and welcome as normal issues;
- prompt injection that changes only the text of the model's own answer. The model has no
  tools and no access to data;
- `fastapi-assistant run-code` running code that the model wrote. That is its purpose, in
  closed containers. A way out of the container is in scope;
- vulnerabilities of the platforms: Cloudflare, Google Cloud, Hugging Face, Neon, Upstash,
  Kaggle and GitHub;
- vulnerabilities of dependencies without a shown effect on this project;
- denial of service by volume, social engineering and physical attacks;
- the output of a scanner without a shown effect.

## Accepted risks

These risks are known and reviewed. A report that only repeats one of them is closed with a
link to this section.

### diskcache: PYSEC-2026-2447

`diskcache` deserialises cached values unsafely. No fixed release exists: the advisory names
releases up to 5.6.3, and 5.6.4, the version in the lock, changes only the version number
and the publishing workflow.

- **Why it is installed:** `llama-cpp-python` depends on it for its optional
  `LlamaDiskCache`.
- **Why it is accepted:** the service never creates a `LlamaDiskCache`, so it does not reach
  the vulnerable code.
- **When it ends:** with a fixed release of `diskcache`, or if the service starts to use a
  cache on disk.

### Pillow: GHSA-rr9w-vmjp-9cg9

Also known as CVE-2026-137940. In Pillow 13.0.0 and older, integer division in
`PIL.ImageMath` can raise a hardware exception. The
[fix](https://github.com/python-pillow/Pillow/pull/10641) is merged upstream and planned for
release 13.1.0.

- **Why it is installed:** `fastembed` depends on it for its image models.
- **Why it is accepted:** the service embeds only text, takes no images and never calls
  `ImageMath`.
- **When it ends:** with the update to the fixed release.

The `pip-audit` job in `.github/workflows/security.yml` ignores exactly these two
advisories. Any other advisory fails it, on every pull request and in a weekly run.

### Decisions that scanners report

- `/health` and `/ready` are public.
- CORS allows every origin by default, because authentication never uses cookies.
- `fastapi-assistant keys create` prints a new key once, in the terminal of the operator.
  Keys are random values of 256 bits and are stored as SHA-256 hashes.

The [security audit](docs/security/SECURITY_AUDIT.md) has the threat model, the reasons and
the status of every finding.

## Automated checks

| Check | Finds | Runs |
| --- | --- | --- |
| CodeQL | Vulnerable patterns in the code | Pull requests, `main`, weekly |
| gitleaks | Secrets in the whole history | Pull requests and `main` |
| Trivy | Known vulnerabilities in the container image. Fixable ones of high or critical severity fail the check | Pull requests, `main`, every release |
| `pip-audit` | Known vulnerabilities in the locked Python packages | Pull requests, `main`, weekly |
| `npm audit` | Known vulnerabilities in the packages of the Worker and the web UI | Pull requests, `main`, weekly |
| Dependency review | Vulnerable packages that a pull request adds | Pull requests |
