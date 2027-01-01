# Web UI

The browser workspace of the FastAPI Niche Assistant: React 19, TypeScript and Vite, no
UI framework and no server of its own. It is a chat for FastAPI questions that also shows
how each answer was made: streamed tokens, the documentation passages behind it, token
usage and latency, the edge cache and rate-limit headers, back-pressure (429/503 with
`Retry-After`), and the request as code for either of the two API styles.

## Run it

```bash
npm install
npm run dev          # http://localhost:5173
```

The dev server proxies `/generate`, `/v1`, `/health`, `/ready`, `/docs`, `/redoc` and
`/openapi.json` to `http://localhost:8000` (override with `VITE_DEV_API_TARGET`), so
start the API first, for example:

```bash
API_KEY=dev fastapi-assistant serve
```

Then choose "Enter API key" and paste `dev`.

```bash
npm run typecheck    # tsc --noEmit
npm test             # vitest (jsdom), including tests of the whole App with a mocked fetch
npm run build        # writes dist/
```

## What it does

- **A new chat.** The state of the model from `/health` (version, fine-tuned or base
  model, ready or starting), how the server can be used, and example questions, each
  beside the title of the FastAPI documentation page that covers it. The examples are
  the exported constant `EXAMPLES` in `src/examples.ts`.
- **Backup model.** When the service cannot be reached, the edge may let another model answer
  (`X-Served-By: backup`). The answer then says so and cannot be rated.
- **Access.** `/health` may report `access`: `"public"` (no key needed, rate-limited
  per IP at the edge) or `"key"`. A server that needs a key and has none saved says so,
  and a question asked anyway opens the settings at the key field instead of being
  sent. Older servers omit the field and are treated as `"key"`.
- **Chats.** Kept in `localStorage`, one key per chat
  (`fastapi-assistant.chat.v1.<id>`), and followed by other tabs of the same browser.
  They can be searched (titles, questions and answers), renamed, exported as Markdown
  and deleted (with Undo), or cleared at once in the settings. Past 100 chats or
  2 million characters the oldest go first, and a notice says so. Which chat is open is
  remembered per tab, in `sessionStorage`. The API key is stored with the settings and
  never in a chat, an export or a snippet.
- **Questions.** The last question can be edited or asked again. Both add a version, so
  the earlier wording and answer stay available. At temperature 0 it would
  mostly be the same text again, so "Regenerate" samples at 0.7 and says so in the details.
- **Answers.** Streamed Markdown with a caret where the next token will appear, code
  blocks whose header names the path operations they declare (`POST /items/`, read from
  the `@app.post(...)` decorators), the passages the model was given as numbered links,
  copy, and a rating with an optional comment for answers that ended normally.
- **The check of the code.** What `api_check` found is listed under the answer once it is
  complete: what does not exist, up to three similar names that do, and an import line to
  copy where only one can be meant. If only imports are missing it is a hint, otherwise a
  warning. An answer without a finding gets no mention, because most of those are still not
  fully right. The announcement for screen readers and the Markdown export say the same
  (`src/state/apiCheck.ts`). Older servers do not send the field, and nothing is shown.
- **Details.** Beside the chat, for the answer it was opened on: the sources with their
  scores, the numbers of the run (model, settings, tokens, time to first token, speed,
  finish reason, edge cache, request id) and the same request as curl, Python or
  JavaScript. A row whose value the server did not report is left out.
- **When something goes wrong.** Each outcome says what happened and offers what helps:
  a 429 or 503 counts down its `Retry-After` and asks again by itself, a 401 leads to
  the key, an answer that reached its token limit can be asked again with a higher one,
  and offline, a broken stream, a refused question and a server that is starting are
  told apart (`src/state/outcome.ts`).
- **Keyboard.** `Enter` sends, `Shift+Enter` starts a new line, `Ctrl+K` searches the
  chats, `Alt+N` starts a new one, `Escape` stops the answer or closes what is open, and
  `?` lists them (`Cmd` and `Option` on a Mac).
- **Theme.** System, light or dark, stored as `fastapi-assistant.theme.v1` and applied
  as `data-theme` on `<html>`; "system" follows `prefers-color-scheme`. The colours are
  CSS custom properties in `src/styles/tokens.css`: pine green for the brand and for
  code blocks, which look the same in both themes, and pink for what is chosen. A test
  (`test/colours.test.ts`) checks that every text colour is readable on its background.
- **Type.** Red Hat Text for the interface and the answers, Red Hat Mono only for
  code, endpoints, header names and identifiers. Both are variable fonts from
  Fontsource, bundled by Vite and served from this origin.
- **Layout.** Three columns: chats, chat and details. Below 1200px the details are a
  drawer, below 900px the chats are one too. Drawers and dialogs are native `<dialog>`
  elements, which keep the focus inside and give it back.
- **Accessibility.** Text meets WCAG AA contrast in both themes, controls have labels
  and visible focus rings, and touch targets are at least 40px. One polite live region
  announces when an answer starts and ends rather than every token. Animations stop
  under `prefers-reduced-motion`.

The Content-Security-Policy in `public/_headers` allows no external or inline scripts
and styles and fonts only from this site, so the fonts are bundled rather than loaded
from a font service, the icons are inline SVG, and the theme is applied from `main.tsx`
before the first render rather than from an inline script.

## How it is deployed

`deploy/cloudflare-worker/wrangler.toml` declares `dist/` as Workers Static Assets.
Requests that match a built file (`/`, `/assets/*`, `/favicon.svg`) are served by
Cloudflare without running the Worker; every other path falls through to the Worker, so
the API and its 404 rule are unchanged. UI and API share one hostname, which is why the
UI needs no CORS configuration and can read the edge's `X-Cache` and `X-RateLimit-*`
headers. The release workflow runs `npm ci && npm run build` here before
`wrangler deploy` on every release, so a merge to `main` that changes the UI goes live
with the next Release run. A manual `wrangler deploy`
([RUNBOOK.md](../docs/operations/RUNBOOK.md#deploy-the-worker-by-hand-emergency-fallback))
is only for local testing or an emergency. `wrangler dev` also needs `dist/` to exist.

Do not add a file to `public/` named after an API path (`generate`, `v1`, `health`,
`ready`, `docs`, `redoc`, `openapi.json`, `metrics`): it would shadow the API. A unit
test checks this.

Settings allow an explicit API base URL for pointing a local UI at another host.
In that case only responses that come from the origin carry CORS headers; responses
generated at the edge (401, 429, cache hits) do not, and the browser reports them as
network errors.

## Layout

```text
src/
  App.tsx            puts the panels, the dialogs and the shortcuts together
  examples.ts        EXAMPLES, the questions offered in a new chat; the release job also
                     asks them to fill the edge cache (scripts/warm-cache.ts)
  links.ts           the docs site and the GitHub repository
  api/types.ts       request/response types mirroring schemas.py
  api/requests.ts    generateRequest and chatRequest: the exact bodies this page sends
  api/sse.ts         dependency-free SSE parser (fetch + ReadableStream; EventSource cannot POST)
  api/client.ts      askNative (/generate), askChat (/v1/chat/completions), feedback, health,
                     ApiError with status/Retry-After/request id; one AnswerEvent stream for both APIs
  api/check.ts       reads the `api_check` of an answer
  api/snippets.ts    curl / Python / JavaScript snippet builders
  state/             pure functions: chat (model and reducer: chats, exchanges, versions),
                     chatStorage (limits, damaged entries, migration), chatList (groups and
                     search), outcome (what to say when an answer did not end normally),
                     apiCheck (what to say about its code), run (the rows of the details),
                     export, settings (bounded to the API's limits), access, theme, layout,
                     storage
  hooks/             useChats (ask, stop, retry on 429/503, versions, rating), useHealth
                     (30 s poll, paused when hidden), useFollow (scrolling with the text),
                     useShortcuts, useAnnouncement, useRefocus and smaller ones
  components/        Rail and ChatRow (the chat list), TopBar, Transcript with Question and
                     AnswerView (AnswerNotice, BackupNotice, CheckNotice, Sources, Feedback, Markdown),
                     Composer, Inspector (the details), EmptyState, ServiceState, RetryBanner,
                     SettingsDialog, ShortcutsDialog, ConfirmDialog, and the shared Dialog,
                     Menu, Tabs, Toast, Progress, Keys, CopyButton, ExternalLink, Icons
  styles/            tokens, base and controls, then one file per part of the page
test/                unit tests for api/ and state/; component tests of the whole App with a
                     mocked fetch (asking, versions, chats, access, settings, shortcuts)
```

`generateRequest` and `EXAMPLES` import nothing but types, so a script can build the
same request as this page, for example to fill the edge cache with the example answers.

Pinned dependencies: react, react-dom, react-markdown, remark-gfm, rehype-highlight,
highlight.js (only the languages the model emits are registered), and the fonts
@fontsource-variable/red-hat-text and @fontsource-variable/red-hat-mono. Dev: vite,
@vitejs/plugin-react, typescript, vitest, jsdom, Testing Library.
