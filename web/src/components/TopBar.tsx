import { useRef, useState } from "react";

import type { HealthState } from "../hooks/useHealth";
import { useRefocus } from "../hooks/useRefocus";
import type { Chat } from "../state/chat";
import { canExport } from "../state/export";
import type { ChatRowActions } from "./ChatRow";
import { RenameField } from "./ChatRow";
import { DownloadIcon, InspectorIcon, PencilIcon, PlusIcon, RailIcon, TrashIcon } from "./Icons";
import { Menu } from "./Menu";
import { ServiceState } from "./ServiceState";

interface Props {
  chat: Chat | null;
  actions: ChatRowActions;
  health: HealthState;
  onService: () => void;
  /** Null while the chat list is on screen. */
  onShowRail: (() => void) | null;
  onNewChat: () => void;
  inspectorOpen: boolean;
  onInspector: () => void;
}

/** The name of the chat on screen, the state of the model, and the panel switches. */
export function TopBar({
  chat,
  actions,
  health,
  onService,
  onShowRail,
  onNewChat,
  inspectorOpen,
  onInspector,
}: Props) {
  const [renaming, setRenaming] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);
  useRefocus(renaming, menuButton);
  return (
    <header className="topbar">
      {onShowRail ? (
        <button
          type="button"
          className="btn btn--icon btn--quiet"
          onClick={onShowRail}
          aria-label="Show chats"
          title="Show chats"
        >
          <RailIcon size={18} />
        </button>
      ) : null}
      {chat && renaming ? (
        <RenameField
          title={chat.title}
          onDone={(value) => {
            setRenaming(false);
            if (value) actions.onRename(chat.id, value);
          }}
        />
      ) : (
        <h1 className="topbar__title" title={chat?.title}>
          {chat?.title ?? "New chat"}
        </h1>
      )}
      {chat && !renaming ? (
        <Menu
          label="Actions for this chat"
          buttonRef={menuButton}
          items={[
            { label: "Rename", icon: <PencilIcon />, onSelect: () => setRenaming(true) },
            {
              label: "Download as Markdown",
              icon: <DownloadIcon />,
              onSelect: () => actions.onDownload(chat.id),
              disabled: !canExport(chat),
            },
            {
              label: "Delete",
              icon: <TrashIcon />,
              onSelect: () => actions.onDelete(chat.id),
              danger: true,
            },
          ]}
        />
      ) : null}
      <div className="topbar__end">
        <button type="button" className="btn btn--quiet topbar__service" onClick={onService} title="Service details">
          <ServiceState state={health} short />
        </button>
        {onShowRail && chat ? (
          <button
            type="button"
            className="btn btn--icon btn--quiet"
            onClick={onNewChat}
            aria-label="New chat"
            title="New chat"
          >
            <PlusIcon size={18} />
          </button>
        ) : null}
        <button
          type="button"
          className={`btn btn--icon btn--quiet ${inspectorOpen ? "btn--active" : ""}`}
          onClick={onInspector}
          aria-expanded={inspectorOpen}
          aria-label="Answer details"
          title="Answer details"
        >
          <InspectorIcon size={18} />
        </button>
      </div>
    </header>
  );
}
