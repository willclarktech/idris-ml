# mk/install.mk — local-prefix installs (install-core/gym/
# transformers/notebook/examples) + per-package type-check targets
# (check-*).

# Install core library to local prefix (needed before building examples/tests).
# `--build-dir` keys the per-package ttc cache on the active BUILD_KEY so
# `BACKEND=tape` and `BACKEND=torch` (etc.) each have their own warm cache.
#
# Every install-* target deps $(BUILD)/.library-cache-stamp so the
# stale-ttc wipe in its recipe runs BEFORE any `idris2 --install`
# starts. Without this the stamp was only a sibling prereq of the
# `install` aggregate: serially the wipe ran after the installs
# (letting a stale-inlined ttc reach the prefix), and under `make -j`
# it ran concurrently — `rm -rf $(BUILD)/ttc-*` deleting build dirs
# mid-elaboration (observed: install-gym/install-core dying with no
# output inside example-checkpoint-demo under MAKEFLAGS=-j2).
.PHONY: install-random install-core install-backend-packages install-gym \
        install-transformers install-notebook install-examples install-test-harness install \
        check-idris-ml check-gym check-transformers check-idris check

# Install idris-random to local prefix. A leaf: `depends = base` only, and
# both idris-ml and idris-gym build against it, so it goes first.
install-random: $(BUILD)/.library-cache-stamp
	@cd packages/idris-random && IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-random --install idris-random.ipkg > $(CURDIR)/$(BUILD)/ttc-idris-random-install.log 2>&1 || { tail -40 $(CURDIR)/$(BUILD)/ttc-idris-random-install.log; exit 1; }

install-core: install-random backend $(BUILD)/.library-cache-stamp
	@cd packages/idris-ml && IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-ml --install idris-ml.ipkg > $(CURDIR)/$(BUILD)/ttc-idris-ml-install.log 2>&1 || { tail -40 $(CURDIR)/$(BUILD)/ttc-idris-ml-install.log; exit 1; }

# Install the three backend packages (idris-ml-tape, idris-ml-torch,
# idris-ml-mlx) to the local prefix, whatever BACKEND lists: their Idris
# modules build on every host, since a backend's own library is opened at
# runtime by its loader, not at build time. The examples and test ipkgs,
# whose generated lane module imports whichever backend the lane names,
# depend on all three; BACKEND decides which backend libraries are built and
# which `-p idris-ml-<b>` flags IDRIS_FLAGS passes.
install-backend-packages: install-core
	@for b in $(BACKEND_PACKAGES); do \
	  log=$(CURDIR)/$(BUILD)/ttc-$$b-install.log; \
	  (cd packages/$$b && IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-$$b --install $$b.ipkg) > $$log 2>&1 || { tail -40 $$log; exit 1; }; \
	done

# Install gym to local prefix
install-gym: install-random $(BUILD)/.library-cache-stamp
	@cd packages/idris-gym && IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-gym --install idris-gym.ipkg > $(CURDIR)/$(BUILD)/ttc-idris-gym-install.log 2>&1 || { tail -40 $(CURDIR)/$(BUILD)/ttc-idris-gym-install.log; exit 1; }

# Install idris-transformers (HF-aligned model library) to local prefix.
# Depends on install-core because every Transformers.* module imports from
# idris-ml.
install-transformers: install-core
	@cd packages/idris-transformers && IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-transformers --install idris-transformers.ipkg > $(CURDIR)/$(BUILD)/ttc-idris-transformers-install.log 2>&1 || { tail -40 $(CURDIR)/$(BUILD)/ttc-idris-transformers-install.log; exit 1; }
	@# Vendor elab-util and the parser-json closure into the local prefix.
	@# Transformers' state records derive `gcast` via `%runElab derive`
	@# (Language.Reflection.Util), and idris-ml reads JSON through
	@# parser-json, so the .ttc transitively import both — EXTERNAL pack-
	@# collection packages, NOT compiler-bundled like contrib/linear. Example
	@# builds override IDRIS2_PACKAGE_PATH (config.mk) and can't rely on pack's
	@# store being on it — it's absent inside the `nix develop` CI shell, where
	@# `pack package-path` returns nothing, collapsing the path to the local
	@# prefix alone. So the prefix must carry every non-bundled dep the examples
	@# load transitively (same reason idris-ml/idris-gym/idris-transformers are
	@# installed here). Without this, `make example-bert-inference` and the
	@# *-roundtrip e2e gates fail with "Module Language.Reflection.Util not
	@# found". Idempotent; no-op for a package pack can't locate.
	@for pkg in elab-util parser-json parser ilex-core bytestring array algebra ref1; do \
	  pkgsrc=$$(pack package-path 2>/dev/null | tr ':' '\n' | grep "/$$pkg/" | head -1); \
	  if [ -n "$$pkgsrc" ] && [ -d "$$pkgsrc" ]; then \
	    cp -R "$$pkgsrc"/$$pkg-* $(IDRIS2_LOCAL)/idris2-0.8.0/ 2>/dev/null || true; \
	  fi; \
	done

# Install notebook prelude to local prefix
install-notebook: install-backend-packages install-transformers
	@cd packages/idris-ml-notebook && IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-ml-notebook --install idris-ml-notebook.ipkg > $(CURDIR)/$(BUILD)/ttc-idris-ml-notebook-install.log 2>&1 || { tail -40 $(CURDIR)/$(BUILD)/ttc-idris-ml-notebook-install.log; exit 1; }

# Install idris-ml-examples as a library (needed by its test harness)
install-examples: install-backend-packages install-gym install-transformers $(BUILDCONFIG_IDR)
	@cd packages/idris-ml-examples && IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-ml-examples --install idris-ml-examples.ipkg > $(CURDIR)/$(BUILD)/ttc-idris-ml-examples-install.log 2>&1 || { tail -40 $(CURDIR)/$(BUILD)/ttc-idris-ml-examples-install.log; exit 1; }

# Install the shared test harness (Test.Harness) used by every package's
# test/ suite. Pure-Idris harness PLUS hedgehog adapter. Since
# adding the hedgehog dep, idris-test must be installed via pack
# (nix's idris2 doesn't know hedgehog). The pack-managed test
# ipkgs (idris-ml-tests etc.) pick it up automatically; this
# explicit recipe stays for callers that need a pre-installed
# idris-test in pack's collection (idempotent).
install-test-harness:
	@pack --no-prompt install idris-test >/dev/null

# Install all Idris packages locally. install-test-harness is NOT
# in the chain — pack lazily installs idris-test the first time
# any tests ipkg references it.
install: install-random install-core install-backend-packages install-gym install-transformers install-notebook install-examples

# Type-check the idris-ml core library only. Fastest single-package
# gate. The `check` aggregator below is the daily-driver default.
#
# Depends on install-core (not raw backend) so that under `make -j`,
# check-idris-ml is serialized AFTER install-core. Both share the
# `$(BUILD)/ttc-idris-ml` directory; running them in parallel would
# race on the TTC cache. install-core elaborates idris-ml in --install
# mode and writes the TTC files; the --build invocation below is then
# a fast TTC-hit no-op. The downstream win: check-gym, check-transformers,
# and check-notebook run concurrently with this step once install-core
# completes, dropping `make -j4 check` wall-clock to ~slowest-single-
# package elaboration. install-core is a write to IDRIS2_LOCAL/, which
# is already a per-checkout prefix — harmless side effect.
check-idris-ml: install-core
	cd packages/idris-ml && $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-ml --build idris-ml.ipkg

# Type-check gym package
check-gym:
	cd packages/idris-gym && $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-gym --build idris-gym.ipkg

# Type-check idris-transformers package (depends on idris-ml being installed).
check-transformers: install-core
	cd packages/idris-transformers && IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) --build-dir $(CURDIR)/$(BUILD)/ttc-idris-transformers --build idris-transformers.ipkg

# Default `check` aggregator — type-check every Idris-side library
# package (core + gym + transformers + notebook). Does NOT build
# example executables; for that, run `check-examples` (~20-60 min)
# or `check-all` (libs + examples). C is built via `make backend` —
# there's no `check-c` because the C compile step IS the type-check.
# Wall-clock on a warm tree is a few minutes; cold is longer.
check-idris: check-idris-ml check-gym check-transformers check-notebook

# Daily-driver alias — same scope as `check-idris`.
check: check-idris
