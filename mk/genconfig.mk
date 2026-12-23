# mk/genconfig.mk — the generated lane modules. BuildConfig (examples) and
# the two Test.Config modules (idris-ml's and idris-transformers' tests) are
# emitted per (BACKEND, MLX_DEVICE, TORCH_DEVICE, …) via sed, with a stamp so
# no-op rebuilds skip TTC churn. No library module is generated: each
# backend is its own package, and these modules only pick among them.

# The tuple the generated modules depend on. The stamp records it so the
# generation step only writes a source file when the lane changes
# (avoiding TTC churn on no-op rebuilds).
BUILDCONFIG_KEY := $(PRIMARY):$(MLX_DEVICE):$(TORCH_DEVICE):$(HARDWARE_RESOLVED):$(MACHINE_RESOLVED):$(TORCH_DTYPE):$(MLX_DTYPE):$(TAPE_DTYPE)
BUILDCONFIG_IDR := packages/idris-ml-examples/src/BuildConfig.idr
BUILDCONFIG_IN  := packages/idris-ml-examples/src/BuildConfig.idr.in

# Generated `Test.Config` for the Idris unit test suite; lives in the test
# sourcedir (colocated under src/Test/ — dual-ipkg pattern, see
# docs/develop/testing.md).
TESTCONFIG_IDR := packages/idris-ml/src/Test/Config.idr
TESTCONFIG_IN  := packages/idris-ml/src/Test/Config.idr.in

# Sibling Test.Config for the idris-transformers test ipkg. The two ipkgs
# can't share a generated module (different sourcedirs), so each gets its
# own resolved copy from its own template.
IDRIS_TRANSFORMERS_TESTCONFIG_IDR := packages/idris-transformers/src/Test/Config.idr
IDRIS_TRANSFORMERS_TESTCONFIG_IN  := packages/idris-transformers/src/Test/Config.idr.in

# Always-touch the stamp so it's at least as fresh as the current `make`
# invocation, even when content matches. Without the trailing touch, a
# *different* backend set rewriting BuildConfig.idr (mtime bumps) would
# leave this set's stamp older than the (now-other-content) BuildConfig.idr,
# Make would consider BuildConfig.idr "fresh" relative to its dep, and skip
# the recipe — leaving torch content on disk during a tape build. The
# recipe for the generated `.idr` is cmp-then-mv, so always-running is
# essentially free when content matches.
$(BUILD)/.buildconfig-stamp: FORCE | $(BUILD)
	@if [ "$$(cat $@ 2>/dev/null)" != "$(BUILDCONFIG_KEY)" ]; then echo "$(BUILDCONFIG_KEY)" > $@; else touch $@; fi

# Shared shell snippet: resolve the lane from (MACHINE_RESOLVED, PRIMARY,
# HARDWARE_RESOLVED) and the per-backend dtype overrides. Sets, for the
# caller's sed:
#   MTAG        the Idris Machine tag            (MacMSeries, LinuxCpu, …)
#   BTAG        the backend's BackendLib tag     (TapeBackend, …)
#   HTAG        the Idris Hardware tag           (Cpu, AppleGpu, Cuda 0)
#   LANE_TOKEN  the backend's module and loader name (Tape → Ml.Executor.Tape,
#               loadTape, withTape)
#   LANE_EX     the lane's executor, spelled out (`TorchExecutor TMps`)
#   LANE_F      the lane's dtype, spelled out (`F32`), or the <BACKEND>_DTYPE
#               override
#   SIMPLE_EX   `Ml.Executor.<B>.Simple.Ex` at the lane's hardware
#   SIMPLE_F    `Ml.Executor.<B>.Simple.F` at the lane's hardware, or the
#               override
# The generated module states `Ex = SIMPLE_EX` and `F = SIMPLE_F` as `Refl`
# proofs, so a LANE_EX / LANE_F here that disagrees with the backend's
# `Simple` module fails to compile. The cell is spelled out rather than
# written as SIMPLE_EX because a module importing the generated one does not
# import `Simple` (its `Ex` would clash), and Idris cannot unfold a name its
# importer cannot see.
# The hardware each backend runs on mirrors its `Preset` instances in
# packages/idris-ml-<b>/src/Ml/Executor/<B>/Core.idr; a combination with no
# Preset (tape on metal) fails the generated module's `backendHasPreset`.
# Each line ends with `\` so the expansion stays one shell command with the
# caller's trailing `sed`.
define GEN_LANE
case "$(MACHINE_RESOLVED)" in \
		mac-m-series)   MTAG="MacMSeries" ;; \
		mac-intel)      MTAG="MacIntel" ;; \
		intel-cuda-*)   MTAG="IntelCuda $$(echo $(MACHINE_RESOLVED) | sed 's/intel-cuda-//')" ;; \
		linux-cpu)      MTAG="LinuxCpu" ;; \
		linux-cuda-*)   MTAG="LinuxCuda $$(echo $(MACHINE_RESOLVED) | sed 's/linux-cuda-//')" ;; \
		*)              MTAG="MacMSeries" ;; \
	esac; \
	case "$(HARDWARE_RESOLVED)" in \
		cpu)    HTAG="Cpu" ;;       \
		metal)  HTAG="AppleGpu" ;;  \
		cuda)   HTAG="Cuda 0" ;;    \
		*)      HTAG="Cpu" ;;       \
	esac; \
	case "$(PRIMARY)/$(HARDWARE_RESOLVED)" in \
		torch/cpu)    LANE_TOKEN="Torch"; LANE_HW=" TCpu";       LANE_F="F64" ;; \
		torch/metal)  LANE_TOKEN="Torch"; LANE_HW=" TMps";       LANE_F="F32" ;; \
		torch/cuda)   LANE_TOKEN="Torch"; LANE_HW=" (TCuda 0)";  LANE_F="F64" ;; \
		mlx/cpu)      LANE_TOKEN="Mlx";   LANE_HW=" MCpu";       LANE_F="F64" ;; \
		mlx/metal)    LANE_TOKEN="Mlx";   LANE_HW=" MGpu";       LANE_F="F32" ;; \
		*)            LANE_TOKEN="Tape";  LANE_HW="";            LANE_F="F64" ;; \
	esac; \
	BTAG="$${LANE_TOKEN}Backend"; \
	LANE_EX="$${LANE_TOKEN}Executor$${LANE_HW}"; \
	SIMPLE_EX="Ml.Executor.$${LANE_TOKEN}.Simple.Ex$${LANE_HW}"; \
	SIMPLE_F="Ml.Executor.$${LANE_TOKEN}.Simple.F$${LANE_HW}"; \
	OVERRIDE_F=""; \
	if [ -n "$(TORCH_DTYPE)" ] && [ "$$LANE_TOKEN" = "Torch" ]; then OVERRIDE_F="$(TORCH_DTYPE)"; fi; \
	if [ -n "$(MLX_DTYPE)"   ] && [ "$$LANE_TOKEN" = "Mlx"   ]; then OVERRIDE_F="$(MLX_DTYPE)";   fi; \
	if [ -n "$(TAPE_DTYPE)"  ] && [ "$$LANE_TOKEN" = "Tape"  ]; then OVERRIDE_F="$(TAPE_DTYPE)";  fi; \
	if [ -n "$$OVERRIDE_F" ]; then LANE_F="$$OVERRIDE_F"; SIMPLE_F="$$OVERRIDE_F"; fi;
endef

# Render template $< into $@ with the lane GEN_LANE resolved. Write-if-
# different: render to `.tmp`, then `cmp` against the existing generated
# file and `mv` only when content actually differs, so reruns within one
# set keep the .idr's mtime stable and the per-set ttc cache warm.
define RENDER_LANE_MODULE
	@$(GEN_LANE) \
	sed "s|@CHOSEN_MACHINE_TAG@|$$MTAG|g; s|@PRIMARY_BACKEND_TAG@|$$BTAG|g; s|@CHOSEN_HARDWARE_TAG@|$$HTAG|g; s|@LANE_TOKEN@|$$LANE_TOKEN|g; s|@LANE_EX@|$$LANE_EX|g; s|@LANE_F@|$$LANE_F|g; s|@SIMPLE_EX@|$$SIMPLE_EX|g; s|@SIMPLE_F@|$$SIMPLE_F|g; s|@PRIMARY@|$(PRIMARY)|g" $< > $@.tmp; \
	if cmp -s $@.tmp $@ 2>/dev/null; then rm $@.tmp; else mv $@.tmp $@; fi
	@echo "[$(notdir $@)] MACHINE=$(MACHINE_RESOLVED) PRIMARY=$(PRIMARY) HARDWARE=$(HARDWARE_RESOLVED) → Ex = $$(awk -F' = ' '/^Ex = / { print $$2; exit }' $@) / F = $$(awk -F' = ' '/^F = / { print $$2; exit }' $@)"
endef

$(BUILDCONFIG_IDR): $(BUILDCONFIG_IN) $(BUILD)/.buildconfig-stamp
	$(RENDER_LANE_MODULE)

$(TESTCONFIG_IDR): $(TESTCONFIG_IN) $(BUILD)/.buildconfig-stamp
	$(RENDER_LANE_MODULE)

$(IDRIS_TRANSFORMERS_TESTCONFIG_IDR): $(IDRIS_TRANSFORMERS_TESTCONFIG_IN) $(BUILD)/.buildconfig-stamp
	$(RENDER_LANE_MODULE)
