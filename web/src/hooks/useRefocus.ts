import { useEffect, useRef, type RefObject } from "react";

/**
 * When a field that replaced a control goes away, put the focus back on that control,
 * unless the reader has already moved it elsewhere.
 */
export function useRefocus(replaced: boolean, control: RefObject<HTMLElement | null>): void {
  const before = useRef(replaced);
  useEffect(() => {
    if (before.current && !replaced && document.activeElement === document.body) {
      control.current?.focus();
    }
    before.current = replaced;
  }, [replaced, control]);
}
