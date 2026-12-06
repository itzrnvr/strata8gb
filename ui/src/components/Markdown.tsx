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
    <div className="my-4 overflow-hidden rounded-xl border border-border/60 bg-muted/25">
      <div className="flex items-center justify-between gap-2 border-b border-border/50 bg-muted/30 px-2.5 py-1">
        <span className="metric pl-1 text-[11px] lowercase tracking-wide text-muted-foreground">
          {language ?? "code"}
        </span>
        <div className="flex items-center gap-1">
          {long ? (
            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              className="flex h-7 items-center gap-1 rounded-md px-1.5 text-[11px] text-muted-foreground transition-colors hover:bg-background/60 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none max-sm:h-10"
            >
              <ChevronDown className={cn("size-3.5 transition-transform", expanded && "rotate-180")} />
              {expanded ? "Collapse" : "Expand"}
            </button>
          ) : null}
          <button
            type="button"
            onClick={copy}
            className="flex h-7 items-center gap-1 rounded-md px-1.5 text-[11px] text-muted-foreground transition-colors hover:bg-background/60 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none max-sm:h-10"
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
        <pre className="px-3.5 py-3 text-[13px] leading-[1.6]">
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
    <pre className="my-3 overflow-x-auto rounded-xl border border-border/60 bg-muted/30 p-3 text-[13px]">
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
          "rounded-[5px] bg-white/[0.07] px-1.5 py-0.5 font-mono text-[0.875em] break-words text-foreground",
          className,
        )}
        {...inlineRest}
      >
        {children}
      </code>
    );
  },
  p: ({ children }) => <p className="my-3 leading-[1.65] first:mt-0 last:mb-0">{children}</p>,
  h1: ({ children }) => (
    <h1 className="mt-7 mb-3 text-[1.45rem] leading-tight font-semibold tracking-tight text-foreground first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mt-6 mb-2.5 text-[1.2rem] leading-snug font-semibold tracking-tight text-foreground first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mt-5 mb-2 text-[1.02rem] leading-snug font-semibold text-foreground first:mt-0">{children}</h3>
  ),
  h4: ({ children }) => (
    <h4 className="mt-4 mb-1.5 text-[0.95rem] font-semibold text-foreground first:mt-0">{children}</h4>
  ),
  ul: ({ children }) => <ul className="my-3 list-disc space-y-1.5 pl-5 marker:text-muted-foreground">{children}</ul>,
  ol: ({ children }) => <ol className="my-3 list-decimal space-y-1.5 pl-5 marker:text-muted-foreground">{children}</ol>,
  li: ({ children }) => <li className="leading-[1.65] [&>p]:my-0 [&>ul]:my-1.5 [&>ol]:my-1.5">{children}</li>,
  a: ({ children, href }) => {
    const url = safeHref(typeof href === "string" ? href : undefined);
    if (!url) return <span className="break-words">{children}</span>;
    return (
      <a
        href={url}
        target="_blank"
        rel="noreferrer noopener"
        className="rounded-[2px] text-primary underline decoration-primary/40 underline-offset-2 transition-colors hover:decoration-primary focus-visible:ring-2 focus-visible:ring-ring/60 focus-visible:outline-none"
      >
        {children}
      </a>
    );
  },
  strong: ({ children }) => <strong className="font-semibold text-foreground">{children}</strong>,
  em: ({ children }) => <em className="italic">{children}</em>,
  del: ({ children }) => <del className="text-muted-foreground line-through">{children}</del>,
  blockquote: ({ children }) => (
    <blockquote className="my-3 border-l-2 border-primary/30 bg-muted/20 py-0.5 pr-3 pl-3.5 text-muted-foreground">
      {children}
    </blockquote>
  ),
  hr: () => <hr className="my-6 border-border/50" />,
  table: ({ children }) => (
    <div className="my-4 overflow-x-auto rounded-xl border border-border/60">
      <table className="w-full border-collapse text-[13.5px]">{children}</table>
    </div>
  ),
  thead: ({ children }) => <thead className="bg-muted/50">{children}</thead>,
  th: ({ children }) => (
    <th className="border-b border-border/60 px-3 py-2 text-left text-[12px] font-medium tracking-wide text-muted-foreground uppercase">
      {children}
    </th>
  ),
  td: ({ children }) => <td className="border-b border-border/40 px-3 py-2 align-top last:border-b-0">{children}</td>,
  img: ({ src, alt }) => (
    <img
      src={typeof src === "string" ? src : undefined}
      alt={alt ?? ""}
      loading="lazy"
      className="my-3 max-h-[28rem] max-w-full rounded-lg border border-border/50"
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
        "min-w-0 text-[15.5px] leading-[1.65] text-foreground/90 [overflow-wrap:anywhere]",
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
  strong: ({ children }) => <strong className="font-semibold text-foreground">{children}</strong>,
  em: ({ children }) => <em className="italic">{children}</em>,
  del: ({ children }) => <del className="opacity-70 line-through">{children}</del>,
  code: ({ children }) => (
    <code className="rounded-[5px] bg-black/25 px-1.5 py-0.5 font-mono text-[0.875em]">{children}</code>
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
    <div className="min-w-0 text-[15px] leading-[1.6] [overflow-wrap:anywhere] whitespace-pre-wrap">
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
