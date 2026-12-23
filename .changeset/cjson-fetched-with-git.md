---
default: patch
---

# idris-ml fetches cJSON with git and hashes with sha256sum

The C build needs neither `curl` nor `perl`: `make backend` clones cJSON at its pinned tag with `git` and checks every hash with `sha256sum`, so it runs in the pack collection's CI image.
