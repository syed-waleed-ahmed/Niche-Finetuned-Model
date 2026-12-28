import type { ReactNode } from "react";

interface Props {
  href: string;
  children: ReactNode;
  className?: string;
  title?: string;
}

/** A link that opens in a new tab and says so to assistive technology. */
export function ExternalLink({ href, children, className, title }: Props) {
  return (
    <a href={href} className={className} title={title} target="_blank" rel="noreferrer noopener">
      {children}
      <span className="visually-hidden"> (opens in a new tab)</span>
    </a>
  );
}
