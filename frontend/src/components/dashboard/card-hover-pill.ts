import { cn } from "../../lib/utils";

/**
 * The small pill that names where a dashboard card leads, shown while the
 * card is hovered or anything in it has keyboard focus. One class string so
 * every card's link looks the same; the card carries `group`.
 */
export const CARD_HOVER_PILL = cn(
  "rounded-full border bg-background/90 px-3 py-1 text-xs shadow-sm opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100",
);
