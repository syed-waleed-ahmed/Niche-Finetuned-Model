import { useId, useLayoutEffect, useRef, type MouseEvent, type ReactNode } from "react";

import { CloseIcon } from "./Icons";

interface Props {
  title: string;
  onClose: () => void;
  children: ReactNode;
  /** "left" and "right" are drawers along that edge. */
  placement?: "center" | "left" | "right";
  /** For content that brings its own visible heading and close button. */
  bare?: boolean;
  className?: string;
  /** Id of the control to focus on opening; otherwise the first one in the dialog. */
  focusId?: string | undefined;
}

/**
 * A modal dialog or drawer on the native element, which keeps the focus inside, puts the
 * rest of the page out of reach, closes on Escape and gives the focus back. Render it
 * only while it is open.
 */
export function Dialog({
  title,
  onClose,
  children,
  placement = "center",
  bare = false,
  className = "",
  focusId,
}: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  // A layout effect, because its cleanup still finds the element in the page: closing is
  // what returns the focus.
  useLayoutEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    dialog.showModal();
    return () => dialog.close();
  }, []);

  useLayoutEffect(() => {
    if (focusId) document.getElementById(focusId)?.focus();
  }, [focusId]);

  const onMouseDown = (e: MouseEvent<HTMLDialogElement>) => {
    // The content covers the whole box, so the element itself is hit only outside of it.
    if (e.target === e.currentTarget) onClose();
  };

  return (
    <dialog
      ref={ref}
      className={`dialog dialog--${placement} ${className}`}
      {...(bare ? { "aria-label": title } : { "aria-labelledby": titleId })}
      onMouseDown={onMouseDown}
      onCancel={(e) => {
        if (e.target !== e.currentTarget) return;
        e.preventDefault();
        onClose();
      }}
      onClose={(e) => {
        // The browser may close it without asking (a second Escape).
        if (e.target === e.currentTarget && !e.currentTarget.open) onClose();
      }}
    >
      <div className="dialog__box">
        {bare ? null : (
          <div className="dialog__head">
            <h2 className="dialog__title" id={titleId}>
              {title}
            </h2>
            <button type="button" className="btn btn--icon btn--quiet" onClick={onClose} aria-label="Close">
              <CloseIcon size={18} />
            </button>
          </div>
        )}
        {children}
      </div>
    </dialog>
  );
}
