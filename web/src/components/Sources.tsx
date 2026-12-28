import type { Source } from "../api/types";
import { ExternalLink } from "./ExternalLink";

/** The number of a source in the prompt; older servers do not send it. */
function sourceNumber(source: Source, index: number): number {
  return source.number ?? index + 1;
}

function hostAndPath(url: string): string {
  try {
    const u = new URL(url);
    return `${u.host}${u.pathname.replace(/\/$/, "")}`;
  } catch {
    return url;
  }
}

/** Headings come from the Markdown of the documentation, code marks included. */
function titleOf(source: Source): string | null {
  return source.heading.replaceAll("`", "") || null;
}

/** Under an answer: the documentation passages it was given, by number and title. */
export function SourceLinks({ sources }: { sources: Source[] }) {
  return (
    <section className="cited" aria-label="Sources">
      <span className="cited__label" aria-hidden="true">
        Sources
      </span>
      <ol className="cited__list">
        {sources.map((s, i) => {
          const number = sourceNumber(s, i);
          return (
            // The index: two passages of one section have the same address.
            <li key={`${i}-${s.url}`} value={number}>
              <ExternalLink href={s.url} title={titleOf(s) ?? s.url}>
                <span className="cited__number">{number}</span>
                <span className="cited__title">{titleOf(s) ?? hostAndPath(s.url)}</span>
              </ExternalLink>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

/** In the details panel: the same passages with their address and similarity. */
export function SourceList({ sources }: { sources: Source[] }) {
  return (
    <ol className="sources">
      {sources.map((s, i) => {
        const number = sourceNumber(s, i);
        return (
          <li key={`${i}-${s.url}`} value={number} className="source">
            <span className="source__number" aria-hidden="true">
              {number}
            </span>
            <div className="source__body">
              <ExternalLink href={s.url} className="source__title">
                {titleOf(s) ?? s.url}
              </ExternalLink>
              <span className="source__url">{hostAndPath(s.url)}</span>
            </div>
            <span className="source__score" title="Similarity to the question, at most 1">
              <span className="visually-hidden">Similarity </span>
              {s.score.toFixed(2)}
            </span>
          </li>
        );
      })}
    </ol>
  );
}
