# Web UI

The browser interface of the FastAPI Niche Assistant: a chat for FastAPI questions that also
shows how each answer was made. This page is for whoever runs, changes or deploys it. It is
built with React 19, TypeScript and Vite, without a UI framework, and has no server of its
own.

## Run it

CI uses Node.js 22. Start the service first, in the root of the repository:

```bash
API_KEY=dev fastapi-assistant serve
```

Then start the development server in `web/`:

```bash
npm ci
npm run dev          # http://localhost:5173
```

Choose "Enter API key" on the page and paste `dev`.

The development server passes the paths of the API on to `http://localhost:8000`. Set
`VITE_DEV_API_TARGET` for another address. The list of paths is in `vite.config.ts`.

Before you open a pull request:

```bash
npm run typecheck
npm test             # Vitest in jsdom, also the whole page with a stand-in for fetch
npm run build        # writes dist/
```

`npm run build` also writes `public/THIRD_PARTY_NOTICES.txt` from the licenses of the
packages.

## What it does

- **Chats** are kept in the browser (`localStorage`), up to 100 chats or 2 million
  characters. Past that the oldest go first, and a notice says so. They can be searched,
  renamed, exported as Markdown and deleted.
- **Answers** are streamed. An answer shows its sources, what to correct in its code
  (`api_check`), and a rating.
- **Questions** can be edited and asked again. The earlier versions stay. "Regenerate"
  samples at temperature 0.7 if the setting is 0, because the same text would come back
  otherwise.
- **Details** of an answer are its sources with their scores, its tokens, times and cache
  status, and the same request as curl, Python or JavaScript.
- **Access** follows `access` in `/health`: a server that needs a key gets no question
  before one is entered.
- **Failures** say what happened and what helps. After a 429 or 503 the page waits for
  `Retry-After` and asks again by itself, up to 3 attempts, or 6 while the model is
  starting. It does not repeat a question after the monthly limit (`monthly_limit`).
- **Backup model:** an answer with `X-Served-By: backup` says so and cannot be rated.
- **Keyboard:** `?` lists the shortcuts.

Rules that a change has to keep:

- The API key is stored with the settings (`fastapi-assistant.settings.v1`) and appears in
  no chat, export or code snippet.
- An answer that was checked without a finding gets no mention of it, because it can still
  be wrong.
- Every text colour meets WCAG AA contrast in both themes. `test/colours.test.ts` checks the
  pairs, and a new use of a colour needs a new entry there.
- The Content-Security-Policy in `public/_headers` allows scripts, styles and fonts only
  from this site, and no inline scripts. So fonts are bundled, icons are inline SVG, and
  `main.tsx` applies the theme.

## Deployment

The edge Worker serves `dist/` as static assets on the hostname of the API
(`deploy/cloudflare-worker/wrangler.toml`). Cloudflare answers a request that matches a
file, and every other path reaches the Worker. Because both share one hostname, the page
needs no CORS and can read headers such as `X-Cache`.

The Release workflow builds and deploys the page with the Worker, so a change goes live with
the next run on `main`. For a deployment by hand, see the
[runbook](../docs/operations/RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback).

- **Names in `public/`:** a file with the name of an API path, such as `health`, `docs`,
  `mcp` or `metrics`, would hide that path. `test/public-paths.test.ts` checks this for most
  of them.
- **Example questions:** after a deployment, Release runs `scripts/warm-cache.ts`. It sends
  the questions of `src/examples.ts` through the edge, with the request bodies of
  `src/api/requests.ts`, so that the cache has their answers. Both files import nothing but
  types, so that the script can use them.
- **Another API address:** the settings take the base URL of another server. Its origin
  sends CORS headers, but answers of the edge itself (401, 429) have none, and the browser
  reports them as network errors.

## Source layout

```text
src/
  main.tsx      entry: fonts, theme, first render
  App.tsx       puts panels, dialogs and shortcuts together
  examples.ts   the questions offered in a new chat
  links.ts      addresses of the documentation and the repository
  api/          requests, responses and their types, the SSE parser, code snippets
  state/        pure functions: chats and their storage, settings, failures, export, theme
  hooks/        useChats (ask, stop, retry, versions, rating), useHealth (asks every 30 s),
                and smaller ones
  components/   the chat list, the conversation, the details and the dialogs
  styles/       tokens.css with the colours, then one file per part of the page
public/         favicon and the response headers of the static files
scripts/        license notices, and the questions that fill the cache
test/           tests of api/ and state/, and of the whole page
```

`src/api/types.ts` mirrors `src/fastapi_assistant/schemas.py`, and the limits in
`src/state/settings.ts` are those of the API. Change them together.
