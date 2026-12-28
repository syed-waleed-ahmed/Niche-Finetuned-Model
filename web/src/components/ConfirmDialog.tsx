import { Dialog } from "./Dialog";

interface Props {
  title: string;
  text: string;
  confirmLabel: string;
  onConfirm: () => void;
  onClose: () => void;
}

/** Asks before something that cannot be undone. "Cancel" has the focus. */
export function ConfirmDialog({ title, text, confirmLabel, onConfirm, onClose }: Props) {
  return (
    <Dialog title={title} onClose={onClose} className="dialog--small" focusId="confirm-cancel">
      <p className="dialog__text">{text}</p>
      <div className="dialog__foot">
        <button id="confirm-cancel" type="button" className="btn" onClick={onClose}>
          Cancel
        </button>
        <button
          type="button"
          className="btn btn--danger"
          onClick={() => {
            onConfirm();
            onClose();
          }}
        >
          {confirmLabel}
        </button>
      </div>
    </Dialog>
  );
}
