import { t } from "i18next"
import { Toaster as Sonner } from "sonner"

import { useTheme } from "../../lib/theme"

type ToasterProps = React.ComponentProps<typeof Sonner>

const Toaster = ({ ...props }: ToasterProps) => {
  // The raw preference, not the resolved theme: sonner understands
  // "system" itself, so the two stay in agreement by construction.
  const { theme } = useTheme()
  return (
    <Sonner
      theme={theme}
      className="toaster group"
      closeButton
      containerAriaLabel={t("common.notifications", "Notifications")}
      toastOptions={{
        /* eslint-disable i18next/no-literal-string -- class names */
        classNames: {
          toast:
            "group toast group-[.toaster]:bg-background group-[.toaster]:text-foreground group-[.toaster]:border-border group-[.toaster]:shadow-lg",
          description: "group-[.toast]:text-muted-foreground",
          actionButton:
            "group-[.toast]:bg-primary group-[.toast]:text-primary-foreground",
          cancelButton:
            "group-[.toast]:bg-muted group-[.toast]:text-muted-foreground",
        },
        /* eslint-enable i18next/no-literal-string */
      }}
      {...props}
    />
  )
}

export { Toaster }
