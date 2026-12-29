"""While the service writes an answer: how long do other requests take, on the same HTTP/2 connection and on another?"""
import asyncio, json, sys, time
import httpx
URL = "http://127.0.0.1:8080"
async def main():
    kw = dict(http1=False, http2=True, base_url=URL, timeout=90, trust_env=False, headers={"x-api-key": "ci"})
    async with httpx.AsyncClient(**kw) as same, httpx.AsyncClient(**kw) as other:
        for question in ("How do I read a header in a dependency?", "How do I stream a large CSV file to the client?"):
            t0 = time.time(); marks = []; out = []
            async def answer():
                event = ""
                async with same.stream("POST", "/generate", json={"question": question, "stream": True, "max_new_tokens": 140}) as r:
                    async for line in r.aiter_lines():
                        if line.startswith("event:"): event = line[6:].strip()
                        elif line.startswith("data:") and event == "token": marks.append(time.time() - t0)
            async def get(name, client, at, body=None):
                await asyncio.sleep(at); t = time.time()
                r = await (client.post("/generate", json=body) if body else client.get("/health"))
                out.append((name, at, round(time.time() - t, 3), r.headers.get("x-process-time-ms"), r.status_code))
            jobs = [answer()]
            for at in range(1, 14, 2):
                jobs += [get("same", same, at), get("other", other, at + .3)]
            jobs += [get("off-topic", other, 4.6, {"question": "How long do I boil an egg so that the yolk stays soft?", "max_new_tokens": 20})]
            await asyncio.gather(*jobs)
            print(f"\n{question}\n  tokens from {marks[0]:.1f} s to {marks[-1]:.1f} s, {(len(marks) - 1) / (marks[-1] - marks[0]):.1f} per second")
            for name in ("same", "other", "off-topic"): print(f"  {name}:", [f"{a}s: {d} s (app {p} ms, {c})" for n, a, d, p, c in sorted(out) if n == name])
asyncio.run(main())
