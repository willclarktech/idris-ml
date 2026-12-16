# CodeMirror syntax highlighting for Idris 2 (survey)

> **Historical record.** Surveyed 2026-12-16; package versions, dates and
> counts below are as read that day.

The Jupyter kernel (`packages/jupyter/idris_ml_kernel/kernel.py`) reports
`"codemirror_mode": "haskell"` in its `language_info`, so JupyterLab highlights
Idris cells with CodeMirror's Haskell mode. This page records whether an
Idris 2 grammar for CodeMirror 6 exists, and what using one, or writing one,
would take. It changes no code.

**Answer:** one exists. [`@exercism/codemirror-lang-idris`](https://github.com/exercism/codemirror-lang-idris)
is a Lezer grammar for Idris 2, MIT-licensed, first published 2026-11-29.
Using it in JupyterLab needs a JupyterLab frontend extension; changing the
kernel's `codemirror_mode` string on its own does nothing useful.

## How the kernel's mode reaches the editor

JupyterLab 4 resolves a notebook's language in
[`packages/codemirror/src/mimetype.ts`](https://github.com/jupyterlab/jupyterlab/blob/main/packages/codemirror/src/mimetype.ts)
(`getMimeTypeByLanguage`). When `codemirror_mode` is set, it is passed as is to
the language registry's `findBest`, which looks the string up (1) by language
name or alias, then (2) by MIME type, and otherwise falls back to plain text.
When `codemirror_mode` is absent, the lookup uses `mimetype`, `name` and
`file_extension` instead.

The registry's built-in list
([`packages/codemirror/src/language.ts`](https://github.com/jupyterlab/jupyterlab/blob/main/packages/codemirror/src/language.ts))
has a `Haskell` entry (`text/x-haskell`, `.hs`), loaded from
`@codemirror/legacy-modes/mode/haskell`, and no Idris entry. So the kernel can
only name a language the registry already holds: `"idris2"`, or the kernel's
own `text/x-idris2` MIME type, finds nothing and gives plain text. A new
language enters the registry only through a frontend extension that calls
`IEditorLanguageRegistry.addLanguage` with an `IEditorLanguage`
(`name`, `mime`, optional `alias` and `extensions`, and a `load` returning a
CodeMirror `LanguageSupport`). [IHaskell's JupyterLab 4 extension](https://github.com/IHaskell/IHaskell/pull/1426)
does exactly this for its `ihaskell` language, loading the same legacy Haskell
mode.

## What exists

| Artifact | Kind | Idris 2 | Usable in CodeMirror 6 |
|----------|------|---------|------------------------|
| [`@exercism/codemirror-lang-idris`](https://www.npmjs.com/package/@exercism/codemirror-lang-idris) 1.0.2 | Lezer grammar | yes | yes |
| [kayhide/tree-sitter-idris](https://github.com/kayhide/tree-sitter-idris) | tree-sitter grammar | yes | no; a reference for writing one |
| [`@codemirror/legacy-modes`](https://github.com/codemirror/legacy-modes/tree/main/mode) | CodeMirror 5 stream modes | no Idris mode | Haskell only, the current fallback |
| npm search for `idris` | | | no JupyterLab extension for Idris |

**`@exercism/codemirror-lang-idris`.** Its README describes it as "a Lezer
grammar for Idris 2", built for Exercism's in-browser Idris editor and adapted
from an MIT-licensed Haskell grammar. It provides highlighting, indentation,
folding and autocompletion, and exports one function, `idris()`, returning the
language support. Its sources are `src/syntax.grammar`, an external tokenizer
`src/tokens.ts` (indentation-based layout, nested block comments, doc comments,
pragmas, qualified module names, bang notation) and `src/complete.ts`; its tests
are three Lezer grammar case files (`declarations`, `expressions`, `layout`)
plus editor and completion tests. The README notes that a tab counts as one
column for layout, and that it builds under Bun. Dependencies at 1.0.2:
`@lezer/lr ^1.4.0`, `@lezer/common ^1.2.0`, `@lezer/highlight ^1.2.0`,
`@codemirror/state ^6.4.0`, `@codemirror/language ^6.10.1`,
`@codemirror/autocomplete ^6.18.0`. On the survey date the repository has
11 commits and no stars, and the npm package lists 12 maintainers from the
Exercism organization. It is new and has one known user, Exercism itself.

**tree-sitter-idris.** MIT-licensed, Idris 2 only, and the grammar Helix and
nvim-treesitter use. Its external scanner (about 700 lines of C) implements
layout with an indentation stack (`layout_start`, `layout_end`, layout
semicolons), and `queries/highlights.scm` (about 200 lines) maps keywords,
holes, pragmas, signatures and literals to highlight groups. CodeMirror cannot
load a tree-sitter grammar, but the grammar and the query are a checklist of
the syntax a Lezer grammar has to cover.

## What adopting the Exercism grammar takes

1. **A JupyterLab 4 prebuilt extension.** A small TypeScript plugin that
	requires `IEditorLanguageRegistry` and registers
	`{ name: 'idris2', mime: 'text/x-idris2', extensions: ['idr'], load: async () => idris() }`.
	It ships as a prebuilt labextension inside the kernel's Python package
	(`packages/jupyter`), so `pip install` installs it with no JupyterLab
	rebuild.
2. **A Node.js build step.** Prebuilt extensions are built with
	`@jupyterlab/builder` (`jlpm`). The devShell in `flake.nix` does not list
	Node.js, so the build needs it added, and the npm packages are new
	dependencies that AGENTS.md asks to justify (maintainer, last release,
	measure of use: Exercism, 2026-11-30, Exercism's editor).
3. **Shared CodeMirror modules.** JupyterLab provides `@codemirror/*` and
	`@lezer/*` to extensions as shared modules. The extension has to consume
	those rather than bundle its own copies: two copies of `@codemirror/state`
	in one page is a known CodeMirror 6 failure. The package's caret ranges
	suit this, provided the JupyterLab release in use ships versions at or
	above them.
4. **The kernel and the notebooks change together.** `codemirror_mode` becomes
	`"idris2"` (or is dropped, since `name` and `mimetype` already say
	`idris2` and `text/x-idris2`). Without the extension installed, either
	choice shows plain text where Haskell highlighting shows today, so the
	extension and the kernel change belong in one release. The notebooks under
	`packages/jupyter/notebooks/` store `"codemirror_mode": "haskell"` in their
	metadata and are updated in the same change.
5. **Cells that are not Idris source.** Kernel cells mix Idris with REPL
	commands (`:t`, `:exec`, `:module`). The grammar parses those lines as
	errors; Lezer recovers, so the rest of the cell still highlights. The
	Haskell mode mis-tokenizes them today too.

## What writing a grammar would take

If the Exercism package turns out unsuitable, a grammar written for this
repository has two levels:

1. **Tokens only**, as a CodeMirror 5-style stream parser wrapped with
	`StreamLanguage`: keywords, operators, comments (`--`, nested `{- -}`, `|||`
	doc comments), `%` pragmas, `?` holes, literals, and capitalized versus
	lowercase names. This is a single tokenizer function. CodeMirror's own
	[language-package guide](https://codemirror.net/examples/lang-package/)
	notes that a stream parser "doesn't produce a structured syntax tree", so
	folding and indentation come from heuristics.
2. **A full Lezer grammar**: a `.grammar` file for declarations
	(`data`, `record`, `interface`, `implementation`, `parameters`,
	`namespace`, `mutual`), signatures with implicit `{}`, `auto` and quantity
	(`0`, `1`) binders, `do`, `case`, `let`, `where` and `with` blocks; and an
	external tokenizer with a context tracker for layout, the way `@lezer/python`
	handles indentation. Layout is the expensive part: tree-sitter-idris needs
	its 700-line scanner for it, and the Exercism grammar its `tokens.ts`.
	Lezer's `@lezer/generator` test format covers the grammar test cases.

Either level still needs the JupyterLab extension, the Node.js build and the
kernel change from the previous section.

## Related: Pygments

`codemirror_mode` governs only the live editor. Static rendering (nbconvert's
HTML export, and viewers built on Pygments) reads `pygments_lexer` from
`language_info`, which the kernel does not set. Pygments ships an
`IdrisLexer` (aliases `idris`, `idr`; filenames `*.idr`), so setting
`"pygments_lexer": "idris"` is a separate, one-line change that needs no
frontend code.
