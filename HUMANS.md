---
authorship: human
---

# HUMANS.md

This file is written exclusively by a human for other humans. In the absence of any widely accepted standard, I am using the git attribute `human-written` to indicate this, which you can check by reading [.gitattributes](/.gitattributes) or running this to check any given file:

```sh
git check-attr human-written -- HUMANS.md # prints `set`
```

Human-written markdown files also include this frontmatter:

```md
---
authorship: human
---
```

There are other documents in this repo intended for human consumption, including:

- the root [README.md](/README.md)
- package-level `README.md` files
- [user docs](/docs/users)
- [tutorial notebooks](/packages/jupyter/notebooks/tutorials)
- [example notebooks](/packages/jupyter/notebooks/models)

Care is taken to shape these documents to be valuable to human readers, but I don't guarantee they're written exclusively by a human.

This project would not have got off the ground without coding agents, and I'm genuinely astounded at how far this project has come despite my own limited experience and expertise with many of its core components. If you want more information about how coding agents are used in this project, please read [AI_POLICY.md](/AI_POLICY.md) (which is human-written) and [AGENTS.md](/AGENTS.md) (which is not).

The rest of this document is intended to give you a brief introduction to the project, respecting your valuable and limited human attention.

## Why this project exists

> "Make illegal states unrepresentable." — Yaron Minsky

This project grew out of my dissatisfaction with deep learning frameworks like PyTorch. I found myself spending a lot of time debugging implementations of reinforcement learning algorithms by _visually inspecting code_. This is because it is often faster to read code than to wait for a runtime error to arise from a computationally intensive training run. Or worse, Python's implicit type coercion and operator overloading collude with numpy's broadcasting and PyTorch's simple `Tensor` type to produce a valid program that simply never trains successfully.

The history of [static vs dynamic graphs](/docs/users/static-vs-dynamic-graphs.md) makes it clear that static graphs are generally not a good approach, despite the ability to catch some of these issues before running a program. idris-ml catches multiple issues _at compile time_ through the use of Idris 2's dependent types and linear types, without sacrificing the ergonomics of dynamic graphs.

## Features

idris-ml supports multiple, pluggable backends, and multi-backend workflows are supported as well. The following backends are provided out of the box:

- tape (a reference implementation written from scratch in C)
- libtorch
- mlx

With idris-ml, the following issues can be caught by the Idris 2 compiler:

- tensor shape mismatch
- device mismatch
- backend mismatch
- grad mode misuse
- reuse of a stale model handle
- datatype-device mismatch
- lossy datatype casts (unless marked as explicitly intended)

Besides the main idris-ml package, this repo also includes [several other packages](/packages), including general tooling as well as [a package providing interfaces](/packages/idris-transformers) to Hugging Face transformers.

## State of the project

This project is very much in the "proof of concept" stage and should not be considered production-ready. Having said that, I have successfully used idris-ml to download LLMs from Hugging Face and run them on my laptop with a somewhat reasonable generation speed that is vaguely comparable to PyTorch.

## Getting started

The best way to get started is to take a look at the [tutorial notebooks](/packages/jupyter/notebooks/tutorials).
