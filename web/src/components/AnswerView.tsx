import type { ReactNode } from "react";

import type { RateResult, RetryState } from "../hooks/useChats";
import { isRunning, type Answer, type Exchange } from "../state/chat";
import type { FailureContext, NextStep } from "../state/outcome";
import { isFromBackup } from "../state/run";
import { AnswerNotice } from "./AnswerNotice";
import { BackupNotice } from "./BackupNotice";
import { CheckNotice } from "./CheckNotice";
import { CopyButton } from "./CopyButton";
import { Feedback } from "./Feedback";
import { ChevronLeftIcon, ChevronRightIcon, InspectorIcon, RefreshIcon } from "./Icons";
import { LazyMarkdown } from "./LazyMarkdown";
import { Progress } from "./Progress";
import { SourceLinks } from "./Sources";

interface Props {
  exchange: Exchange;
  answer: Answer;
  /** The last answer of a chat, the only one that can be asked again. */
  last: boolean;
  retry: RetryState | null;
  modelLoaded: boolean | null;
  context: FailureContext;
  onStep: (step: NextStep, answer: Answer) => void;
  onRegenerate: () => void;
  onShow: (exchangeId: string, index: number) => void;
  onRate: (answerId: string, rating: 1 | -1, comment: string) => Promise<RateResult>;
  /** The details panel shows this answer. */
  inspected: boolean;
  onInspect: (answerId: string) => void;
}

/** One version of an answer: its text, its state, and what can be done with it. */
export function AnswerView({
  exchange,
  answer,
  last,
  retry,
  modelLoaded,
  context,
  onStep,
  onRegenerate,
  onShow,
  onRate,
  inspected,
  onInspect,
}: Props) {
  const running = isRunning(answer);
  // While tokens arrive, the stylesheet draws the caret at the end of the last block of
  // the answer, where the next token will appear.
  const writing = answer.status === "streaming" && answer.content !== "";
  return (
    <article className="answer" aria-label="Answer" aria-busy={running}>
      {answer.content ? (
        <div className={writing ? "answer__text answer__text--writing" : "answer__text"}>
          <LazyMarkdown text={answer.content} />
        </div>
      ) : null}
      <BackupNotice answer={answer} />
      <CheckNotice key={answer.id} answer={answer} />
      {answer.sources.length ? <SourceLinks sources={answer.sources} /> : null}
      <AnswerNotice answer={answer} last={last} context={context} onStep={onStep} />
      <div className="answer__foot">
        {running ? (
          <Progress key={answer.startedAt} answer={answer} retry={retry} modelLoaded={modelLoaded} />
        ) : (
          <>
            <Versions exchange={exchange} onShow={onShow} />
            {answer.content ? <CopyButton text={answer.content} ariaLabel="Copy answer as Markdown" /> : null}
            {last && answer.status === "done" ? (
              <Action icon={<RefreshIcon size={14} />} label="Regenerate" onClick={onRegenerate} />
            ) : null}
            {/* The server records only its own answers, and only those that reached their end. */}
            {answer.status === "done" && answer.requestId && !isFromBackup(answer) ? (
              <Feedback key={answer.id} answer={answer} onRate={onRate} />
            ) : null}
            <button
              type="button"
              className={`btn btn--sm btn--quiet answer__details ${inspected ? "btn--active" : ""}`}
              aria-expanded={inspected}
              onClick={() => onInspect(answer.id)}
            >
              <InspectorIcon size={14} />
              Details
            </button>
          </>
        )}
      </div>
    </article>
  );
}

function Action({ icon, label, onClick }: { icon: ReactNode; label: string; onClick: () => void }) {
  return (
    <button type="button" className="btn btn--sm btn--quiet" onClick={onClick}>
      {icon}
      {label}
    </button>
  );
}

function Versions({
  exchange,
  onShow,
}: {
  exchange: Exchange;
  onShow: Props["onShow"];
}) {
  const count = exchange.versions.length;
  if (count < 2) return null;
  const at = exchange.shown;
  return (
    <div className="versions" role="group" aria-label="Versions of this answer">
      <button
        type="button"
        className="btn btn--sm btn--icon btn--quiet"
        aria-label="Previous version"
        disabled={at === 0}
        onClick={() => onShow(exchange.id, at - 1)}
      >
        <ChevronLeftIcon size={14} />
      </button>
      <span className="versions__count" aria-live="polite">
        {at + 1} / {count}
      </span>
      <button
        type="button"
        className="btn btn--sm btn--icon btn--quiet"
        aria-label="Next version"
        disabled={at === count - 1}
        onClick={() => onShow(exchange.id, at + 1)}
      >
        <ChevronRightIcon size={14} />
      </button>
    </div>
  );
}
