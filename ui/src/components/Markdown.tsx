import { Children, isValidElement, memo, useCallback, useState, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { Check, ChevronDown, Copy } from "lucide-react";
import { cn } from "cn";

/**
 * Markdown for chat bodies. `react-markdown` renders to React elements (no HTML string, no
 * `dangerouslySetInnerHTML`), so raw HTML in a model answer stays visible text instead of
 * becoming markup. GFM adds tables, strikethrough and bare-URL autolinks.
 */

const remarkPlugins = [remarkGfm];

/** Clipboard works only in a secure context (`navigator.clipboard` is undefined on http://<ip>`). */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* fall through to the textarea path */
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

/** Only http(s) and mailto targets keep their href; anything else renders as plain text. */
function safeHref(href: string | undefined): string | undefined {
  if (!href) return undefined;
  return /^(https?:|mailto:)/i.test(href.trim()) ? href : undefined;
}

const LONG_CODE_LINES = 18;

function CodeBlock({ language, code }: { language: string | null; code: string }) {
  const [copied, setCopied] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const long = code.split("\n").length > LONG_CODE_LINES;
  const copy = useCallback(() => {
    void copyText(code).then((ok) => {
      if (!ok) return;
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    });
  }, [code]);

  return (
    <div className="group/code my-[0.75em] overflow-hidden rounded-xl border-[0.5px] border-border bg-[var(--ds-bg-neutral)]">
      <div className="flex h-7 items-center justify-between gap-2 px-3.5">
        <span className="metric text-[12px] text-[var(--ds-text-muted)]">{language ?? "code"}</span>
        <div className="flex items-center gap-0.5 opacity-0 transition-opacity group-hover/code:opacity-100 group-focus-within/code:opacity-100 max-sm:opacity-100">
          {long ? (
            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              className="flex h-6 items-center gap-1 rounded-sm px-1.5 text-[12px] text-[var(--ds-text-secondary)] transition-colors hover:bg-[var(--ds-fill-ghost-hover)] hover:text-foreground focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link max-sm:h-10"
            >
              <ChevronDown className={cn("size-3.5 transition-transform", expanded && "rotate-180")} />
              {expanded ? "Collapse" : "Expand"}
            </button>
          ) : null}
          <button
            type="button"
            onClick={copy}
            className="flex h-6 items-center gap-1 rounded-sm px-1.5 text-[12px] text-[var(--ds-text-secondary)] transition-colors hover:bg-[var(--ds-fill-ghost-hover)] hover:text-foreground focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link max-sm:h-10"
            aria-label={copied ? "Copied" : `Copy ${language ?? "code"}`}
          >
            {copied ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
      </div>
      <div
        className={cn(
          "overflow-auto overscroll-contain",
          !expanded && long ? "max-h-[22rem]" : "max-h-[44rem]",
        )}
      >
        <pre className="px-3.5 pt-0 pb-3.5 text-[13px] leading-[19px]">
          <code className="font-mono whitespace-pre">{code}</code>
        </pre>
      </div>
    </div>
  );
}

/** `pre` owns fenced blocks: it reads the language and text off the `code` child it wraps. */
function Pre({ children }: { children?: ReactNode }) {
  const child = Children.toArray(children)[0];
  if (isValidElement<{ className?: string; children?: ReactNode }>(child)) {
    const className = child.props.className ?? "";
    const language = /language-([\w+#.-]+)/.exec(className)?.[1] ?? null;
    const raw = child.props.children;
    const code = (Array.isArray(raw) ? raw.join("") : String(raw ?? "")).replace(/\n$/, "");
    return <CodeBlock language={language} code={code} />;
  }
  return (
    <pre className="my-[0.75em] overflow-x-auto rounded-xl border-[0.5px] border-border bg-[var(--ds-bg-neutral)] px-3.5 py-3 text-[13px] leading-[19px]">
      {children}
    </pre>
  );
}

const components: Components = {
  pre: Pre,
  code: ({ className, children, ...rest }) => {
    // Fenced code is handled by `pre`; anything here is inline code.
    const inlineRest = { ...rest } as Record<string, unknown>;
    delete inlineRest.node;
    return (
      <code
        className={cn(
          "rounded-[4px] bg-[var(--ds-fill-ghost-hover)] px-[0.35em] py-[0.15em] font-mono text-[0.9em] break-words text-foreground",
          className,
        )}
        {...inlineRest}
      >
        {children}
      </code>
    );
  },
  p: ({ children }) => <p className="my-[0.75em] leading-[21px] first:mt-0 last:mb-0">{children}</p>,
  h1: ({ children }) => (
    <h1 className="mt-[1.7em] mb-[0.5em] text-[1.75em] leading-[1.25] font-[520] tracking-[-0.01em] text-foreground first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mt-[1.6em] mb-[0.45em] text-[1.375em] leading-[1.3] font-[520] tracking-[-0.01em] text-foreground first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mt-[1.5em] mb-[0.4em] text-[1.125em] leading-[1.3] font-[520] text-foreground first:mt-0">{children}</h3>
  ),
  h4: ({ children }) => (
    <h4 className="mt-[1.4em] mb-[0.35em] text-[1em] leading-[1.35] font-[520] text-foreground first:mt-0">{children}</h4>
  ),
  ul: ({ children }) => (
    <ul className="my-[0.75em] list-disc space-y-[0.25em] pl-[2em] marker:text-[var(--ds-text-muted)]">{children}</ul>
  ),
  ol: ({ children }) => (
    <ol className="my-[0.75em] list-decimal space-y-[0.25em] pl-[2em] marker:text-[var(--ds-text-muted)]">{children}</ol>
  ),
  li: ({ children }) => (
    <li className="pl-[0.5em] leading-[21px] [&>p]:my-0 [&>ul]:my-1 [&>ol]:my-1">{children}</li>
  ),
  a: ({ children, href }) => {
    const url = safeHref(typeof href === "string" ? href : undefined);
    if (!url) return <span className="break-words">{children}</span>;
    return (
      <a
        href={url}
        target="_blank"
        rel="noreferrer noopener"
        className="rounded-[2px] text-link-text underline decoration-[color-mix(in_srgb,var(--ds-fill-accent)_40%,transparent)] underline-offset-2 transition-colors hover:decoration-[var(--ds-fill-accent)] focus-visible:outline-1 focus-visible:outline-offset-2 focus-visible:outline-link"
      >
        {children}
      </a>
    );
  },
  strong: ({ children }) => <strong className="font-[560] text-foreground">{children}</strong>,
  em: ({ children }) => <em className="italic">{children}</em>,
  del: ({ children }) => <del className="text-[var(--ds-text-muted)] line-through">{children}</del>,
  blockquote: ({ children }) => (
    <blockquote className="my-[0.75em] border-l-4 border-[var(--ds-border-line-muted)] py-0 pr-3 pl-[1em] text-[var(--ds-text-secondary)]">
      {children}
    </blockquote>
  ),
  hr: () => <hr className="my-[1.5em] border-0 border-t border-border" />,
  table: ({ children }) => (
    <div className="my-[0.75em] overflow-x-auto rounded-xl border border-border">
      <table className="w-full border-collapse text-[13px] leading-[19px]">{children}</table>
    </div>
  ),
  thead: ({ children }) => <thead className="bg-[var(--ds-bg-neutral)]">{children}</thead>,
  th: ({ children }) => (
    <th className="border-b border-border px-3 py-2 text-left text-[12px] font-medium text-[var(--ds-text-secondary)]">
      {children}
    </th>
  ),
  td: ({ children }) => <td className="border-b border-border px-3 py-2 align-top last:border-b-0">{children}</td>,
  img: ({ src, alt }) => (
    <img
      src={typeof src === "string" ? src : undefined}
      alt={alt ?? ""}
      loading="lazy"
      className="my-[0.75em] max-h-[28rem] max-w-full rounded-lg border border-border"
    />
  ),
};

/**
 * Memoised on `text`, so a parent re-render (a new stats poll, a sibling message streaming)
 * does not re-parse an unchanged answer. During streaming the same component instance is
 * reused and only the parsed tree is swapped, which keeps the caret and scroll position still.
 */
export const Markdown = memo(function Markdown({ text, className }: { text: string; className?: string }) {
  return (
    <div
      className={cn(
        "min-w-0 text-[15px] leading-[21px] text-foreground [overflow-wrap:anywhere]",
        className,
      )}
    >
      <ReactMarkdown remarkPlugins={remarkPlugins} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  );
});

/** Inline-only markdown for user bubbles: emphasis, inline code, links, strikethrough — no blocks. */
const inlineComponents: Components = {
  p: ({ children }) => <p className="m-0 whitespace-pre-wrap">{children}</p>,
  strong: ({ children }) => <strong className="font-[560] text-foreground">{children}</strong>,
  em: ({ children }) => <em className="italic">{children}</em>,
  del: ({ children }) => <del className="opacity-70 line-through">{children}</del>,
  code: ({ children }) => (
    <code className="rounded-[4px] bg-[var(--ds-fill-ghost-selected)] px-[0.35em] py-[0.15em] font-mono text-[0.9em]">
      {children}
    </code>
  ),
  a: ({ children, href }) => {
    const url = safeHref(typeof href === "string" ? href : undefined);
    return url ? (
      <a href={url} target="_blank" rel="noreferrer noopener" className="underline underline-offset-2">
        {children}
      </a>
    ) : (
      <span>{children}</span>
    );
  },
};

export const InlineMarkdown = memo(function InlineMarkdown({ text }: { text: string }) {
  return (
    <div className="min-w-0 text-[15px] leading-[21px] [overflow-wrap:anywhere] whitespace-pre-wrap">
      <ReactMarkdown
        remarkPlugins={remarkPlugins}
        components={inlineComponents}
        allowedElements={["p", "strong", "em", "code", "del", "a", "br"]}
        unwrapDisallowed
      >
        {text}
      </ReactMarkdown>
    </div>
  );
});

export default Markdown;
