import { SHORTCUT_KEYS } from "../hooks/useShortcuts";
import { Dialog } from "./Dialog";
import { Keys } from "./Keys";

const ROWS: readonly [string, readonly string[]][] = [
  ["Send the question", ["Enter"]],
  ["Start a new line", ["Shift", "Enter"]],
  ["Search chats", SHORTCUT_KEYS.search],
  ["New chat", SHORTCUT_KEYS.newChat],
  ["Stop the answer, or close a panel", SHORTCUT_KEYS.escape],
  ["Show this list", SHORTCUT_KEYS.help],
];

export function ShortcutsDialog({ onClose }: { onClose: () => void }) {
  return (
    <Dialog title="Keyboard shortcuts" onClose={onClose} className="dialog--small">
      <dl className="shortcuts">
        {ROWS.map(([label, keys]) => (
          <div key={label} className="shortcuts__row">
            <dt>{label}</dt>
            <dd>
              <Keys keys={keys} />
            </dd>
          </div>
        ))}
      </dl>
    </Dialog>
  );
}
