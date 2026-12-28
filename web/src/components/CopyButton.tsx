import { useEffect, useState } from "react";

import { CheckIcon, CopyIcon } from "./Icons";

interface Props {
  text: string;
  /** Accessible name when the visible label alone is ambiguous ("Copy code"). */
  ariaLabel?: string;
  iconOnly?: boolean;
}

export function CopyButton({ text, ariaLabel, iconOnly = false }: Props) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");

  useEffect(() => {
    if (state === "idle") return;
    const timer = setTimeout(() => setState("idle"), 1500);
    return () => clearTimeout(timer);
  }, [state]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setState("copied");
    } catch {
      setState("failed");
    }
  };

  return (
    <>
      <button
        type="button"
        className={`btn btn--sm btn--quiet ${iconOnly ? "btn--icon" : ""}`}
        onClick={() => void copy()}
        {...(ariaLabel ? { "aria-label": ariaLabel } : {})}
        {...(iconOnly ? { title: ariaLabel ?? "Copy" } : {})}
      >
        {state === "copied" ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
        {/* Success changes only the icon, so that the neighbours stay where they are. */}
        {state === "failed" ? "Failed" : iconOnly ? null : "Copy"}
      </button>
      {/* A focused button's changed name is rarely read out, so announce the result. */}
      <span className="visually-hidden" aria-live="polite">
        {state === "copied" ? "Copied to the clipboard" : state === "failed" ? "Copy failed" : ""}
      </span>
    </>
  );
}
