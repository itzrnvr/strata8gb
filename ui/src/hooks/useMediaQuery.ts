import * as React from "react";

/** Live `matchMedia` result: re-renders when the query flips, and stays correct after a resize. */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = React.useState(() => {
    if (typeof window === "undefined" || !window.matchMedia) return false;
    return window.matchMedia(query).matches;
  });

  React.useEffect(() => {
    const mql = window.matchMedia(query);
    const onChange = () => setMatches(mql.matches);
    onChange();
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, [query]);

  return matches;
}

/** True below Tailwind's `md` breakpoint (768 px): side panels become drawers. */
export function useIsPhone() {
  return useMediaQuery("(max-width: 767px)");
}

/** True from Tailwind's `xl` breakpoint (1280 px): the metrics rail fits beside the chat. */
export function useIsWide() {
  return useMediaQuery("(min-width: 1280px)");
}
