/**
 * The cards on a category's overview page (Guides, Help, Reference...),
 * without Docusaurus's emoji. Its own card puts a 📄 before every page and
 * a 🗃️ before every folder, and has no setting for it. This list is the
 * part Docusaurus marks safe to replace; the card markup and its classes
 * follow the original, so the look stays the same.
 */
import React from "react";
import clsx from "clsx";
import Link from "@docusaurus/Link";
import Heading from "@theme/Heading";
import {
  filterDocCardListItems,
  findFirstSidebarItemLink,
  useCurrentSidebarSiblings,
  useDocById,
} from "@docusaurus/plugin-content-docs/client";
import type { PropSidebarItem } from "@docusaurus/plugin-content-docs";
import type { Props } from "@theme/DocCardList";
import styles from "./styles.module.css";

function Card({ href, title, description }: { href: string; title: string; description?: string }) {
  return (
    <Link href={href} className={clsx("card padding--lg", styles.card)}>
      <Heading as="h2" className={clsx("text--truncate", styles.title)} title={title}>
        {title}
      </Heading>
      {description && (
        <p className={clsx("text--truncate", styles.description)} title={description}>
          {description}
        </p>
      )}
    </Link>
  );
}

function DocItemCard({ item }: { item: Extract<PropSidebarItem, { type: "link" }> }) {
  const doc = useDocById(item.docId ?? undefined);
  return <Card href={item.href} title={item.label} description={item.description ?? doc?.description} />;
}

function ItemCard({ item }: { item: PropSidebarItem }) {
  if (item.type === "link") return <DocItemCard item={item} />;
  if (item.type === "category") {
    const href = findFirstSidebarItemLink(item);
    return href ? <Card href={href} title={item.label} description={item.description} /> : null;
  }
  return null;
}

// As the original: the current sidebar's siblings only when no items are
// given, because that hook needs a sidebar around it.
function ForCurrentSidebarCategory({ className }: Props): React.JSX.Element {
  return <DocCardList items={useCurrentSidebarSiblings()} className={className} />;
}

export default function DocCardList({ items, className }: Props): React.JSX.Element {
  if (!items) return <ForCurrentSidebarCategory className={className} />;
  const shown = filterDocCardListItems(items);
  return (
    <section className={clsx("row", className)}>
      {shown.map((item, index) => (
        <article key={index} className={clsx("col col--6", styles.item)}>
          <ItemCard item={item} />
        </article>
      ))}
    </section>
  );
}
