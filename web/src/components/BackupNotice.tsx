import { isFromBackup } from "../state/run";
import type { Answer } from "../state/chat";

/** Under an answer that another model wrote, because the service could not be reached. */
export function BackupNotice({ answer }: { answer: Answer }) {
  if (!isFromBackup(answer)) return null;
  return (
    <section className="notice notice--warn" aria-label="Backup model">
      <p className="notice__title">Answered by a backup model</p>
      <p className="notice__text">
        The fine-tuned model could not be reached, so {answer.modelVersion ?? "a general model"}{" "}
        answered. It did not read the FastAPI documentation, and the code was not checked.
      </p>
    </section>
  );
}
