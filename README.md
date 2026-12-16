# Tedeskian

App desktop per macOS basata su Tauri v2, Vite, React, TypeScript e Tailwind CSS v4.

## Prerequisiti

- Node.js
- `pnpm`
- Rust (`rustup` / `cargo`)
- Su macOS per la build finale: Xcode Command Line Tools (`xcode-select --install`)

## Sviluppo locale

```bash
pnpm install
pnpm tauri dev
```

## Build per macOS

Eseguire su un Mac nella cartella del progetto:

```bash
pnpm install
pnpm tauri build
```

I pacchetti `.app` e `.dmg` vengono generati in `src-tauri/target/release/bundle/`.
