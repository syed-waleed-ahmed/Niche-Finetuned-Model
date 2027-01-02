---
title: FastAPI Assistant
sdk: docker
app_port: 8080
pinned: false
license: mit
short_description: Small language model that answers FastAPI questions
---

# FastAPI Assistant on a Hugging Face Space

This folder is an optional backup origin for the [FastAPI Niche
Assistant](https://github.com/syed-waleed-ahmed/Niche-Finetuned-Model). It becomes the root
of a Docker Space, which runs the published image
`ghcr.io/syed-waleed-ahmed/niche-finetuned-model:latest` and builds nothing itself. Docker
Spaces need a paid Hugging Face plan.

## Set it up

1. Create a Space with the Docker SDK and push `Dockerfile` and this `README.md` to it. The
   block at the top of this file is the configuration of the Space.
2. In the settings of the Space, add these secrets, with the values of the other origins:
   `ORIGIN_SHARED_SECRET`, `DATABASE_URL` and `METRICS_TOKEN`.
3. Add the variables that this command prints, run in a checkout of the repository:

    ```bash
    fastapi-assistant export env model-release.json
    ```

4. Add the variables `QUEUE_TIMEOUT_S=60` and `GENERATION_TIMEOUT_S=60`. With the longer
   defaults the edge could give up before the Space answers.
5. For a public demo, also add the variable `PUBLIC_DEMO=true`. Without it the service
   refuses calls that have no key.
6. Append the address of the Space, `https://<user>-<space>.hf.space`, to the repository
   variable `EDGE_ORIGINS`, and run the Release workflow. The edge Worker then asks the
   Space when the origins before it fail.

## Keep it current

- The Space keeps the image that it was built with. Rebuild it after a release.
- After a release of a new model, repeat step 3.
- The service downloads the model, about 1 GB, when it starts, so the first answer after a
  start takes longer.
