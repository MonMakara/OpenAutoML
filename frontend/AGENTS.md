# frontend/AGENTS.md — Frontend Rules

Extends root `AGENTS.md`. Do not contradict root governance rules.

## Structure & Boundaries

- `src/services/`: Centralized backend API communication (`api.js`). UI components must not hardcode raw `fetch()` URLs directly.
- `src/pages/`: Top-level route/workflow views managing page-level state.
- `src/components/`: Small, focused, reusable presentation components.
- `src/index.css` & `src/App.css`: Shared styles and design tokens. Coordinate edits to global CSS variables or layout shells.

## Coding, UX & Security Rules

- Keep components small, readable, and written in clean modern JavaScript (React 19 + Vite).
- Handle **loading**, **empty**, **success**, and **error** states explicitly on every asynchronous view.
- Cancel or ignore in-flight requests cleanly on component unmount (`AbortController`).
- Follow WCAG 2.2 AA accessibility basics: semantic HTML (`main`, `header`, `section`, `button`, `label`), keyboard focusability, `role="status"` / `role="alert"` for dynamic feedback, and clear contrast.
- Never render untrusted dataset content with `dangerouslySetInnerHTML`.
- Never expose backend secrets or private tokens in `VITE_*` environment variables (they are bundled into client JavaScript).

## Verification Commands

Run from `frontend/`:

```bash
npm run lint
npm run build
```

If Node.js or `npm` is unavailable in the environment, report the blocker instead of claiming frontend checks passed.
