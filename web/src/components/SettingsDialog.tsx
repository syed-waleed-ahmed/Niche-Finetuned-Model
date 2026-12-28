import type { ResponseMeta } from "../api/client";
import type { AccessMode } from "../api/types";
import type { HealthHook } from "../hooks/useHealth";
import type { Settings } from "../state/settings";
import type { ThemePreference } from "../state/theme";
import { Dialog } from "./Dialog";
import {
  AccessSettings,
  AnswerSettingsForm,
  AppearanceSettings,
  ChatSettings,
  ServiceDetails,
} from "./SettingsSections";
import { TabPanel, Tabs, tabId } from "./Tabs";

export type SettingsTab = "access" | "answers" | "appearance" | "chats" | "service";

const TABS: readonly { id: SettingsTab; label: string }[] = [
  { id: "answers", label: "Answers" },
  { id: "access", label: "Access" },
  { id: "appearance", label: "Appearance" },
  { id: "chats", label: "Chats" },
  { id: "service", label: "Service" },
];

interface Props {
  tab: SettingsTab;
  onTab: (tab: SettingsTab) => void;
  /** Id of a field to go to, such as the API key. */
  focusId?: string | undefined;
  onClose: () => void;
  settings: Settings;
  onSettings: (patch: Partial<Settings>) => void;
  theme: ThemePreference;
  onTheme: (theme: ThemePreference) => void;
  access: AccessMode | null;
  health: HealthHook;
  apiUrl: string;
  lastMeta: ResponseMeta | null;
  chatCount: number;
  saving: boolean;
  dropped: number;
  onDeleteAll: () => void;
}

/** Every setting, applied as it is changed. */
export function SettingsDialog(props: Props) {
  const { tab, onTab, focusId, onClose, settings, onSettings } = props;
  return (
    <Dialog
      title="Settings"
      onClose={onClose}
      className="dialog--settings"
      focusId={focusId ?? tabId("settings", tab)}
    >
      <div className="settings">
        <Tabs
          label="Settings"
          name="settings"
          tabs={TABS}
          selected={tab}
          onSelect={onTab}
          className="tabs--side"
        />
        <TabPanel name="settings" id={tab} className="settings__panel">
          {tab === "access" ? (
            <AccessSettings settings={settings} onSettings={onSettings} access={props.access} />
          ) : null}
          {tab === "answers" ? (
            <AnswerSettingsForm settings={settings} onSettings={onSettings} />
          ) : null}
          {tab === "appearance" ? (
            <AppearanceSettings theme={props.theme} onTheme={props.onTheme} />
          ) : null}
          {tab === "chats" ? (
            <ChatSettings
              count={props.chatCount}
              saving={props.saving}
              dropped={props.dropped}
              onDeleteAll={props.onDeleteAll}
            />
          ) : null}
          {tab === "service" ? (
            <ServiceDetails
              health={props.health}
              access={props.access}
              apiUrl={props.apiUrl}
              lastMeta={props.lastMeta}
            />
          ) : null}
        </TabPanel>
      </div>
    </Dialog>
  );
}
