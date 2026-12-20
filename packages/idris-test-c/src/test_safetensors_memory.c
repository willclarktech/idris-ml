/* The tape loader refuses an F64 checkpoint whose parameters need more
 * memory than is available, before writing any of them. The limit comes
 * from IDRISML_MEMORY_LIMIT_BYTES, so a four-element checkpoint (32 bytes
 * at F64) stands in for a billion-parameter one. Each Test() forks, so
 * the environment variable and the stderr redirect stay in one test. */

#include <criterion/criterion.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "backend.h"
#include "shared_utils.h"

static const double saved[] = {1.0, 2.0, 3.0, 4.0};

static void scratch_path(char* out, size_t len, const char* name) {
	const char* dir = getenv("TMPDIR");
	snprintf(out, len, "%s/%s", (dir && *dir) ? dir : "/tmp", name);
}

/* Saves `mem.weight` = saved[] as F64 [4], then zeroes it in the registry
   so a load that writes nothing is visible. */
static void save_then_zero(const char* path) {
	param_clear();
	double* buf = calloc(4, sizeof(double));
	param_register("mem.weight", tensor_create_param_1d_f64(4, buf));
	param_load_data(0, saved, 4);
	cr_assert_eq(param_save(path), 0, "param_save");
	const double zero[] = {0.0, 0.0, 0.0, 0.0};
	param_load_data(0, zero, 4);
}

/* Writes a safetensors file holding `mem.weight` = saved[] as F32 [4]:
   16 bytes on disk that become 32 once loaded into an F64 param. */
static void write_f32_then_register_f64(const char* path) {
	static const char header[] =
	    "{\"mem.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
	const float data[] = {1.0f, 2.0f, 3.0f, 4.0f};
	FILE* f = fopen(path, "wb");
	cr_assert(f != NULL, "open '%s'", path);
	uint64_t header_size = sizeof(header) - 1;
	cr_assert(fwrite(&header_size, sizeof(header_size), 1, f) == 1, "header size");
	cr_assert(fwrite(header, 1, header_size, f) == header_size, "header");
	cr_assert(fwrite(data, sizeof(data), 1, f) == 1, "data");
	fclose(f);
	param_clear();
	param_register("mem.weight", tensor_create_param_1d_f64(4, calloc(4, sizeof(double))));
}

/* Saves `mem.weight` = saved[] and `head.weight` = saved[], both F64 [4]
   (64 bytes), then zeroes `mem.weight`. A load with prefix "mem." keeps
   only `mem.weight`, so its estimate is 32 bytes. */
static void save_two_then_zero(const char* path) {
	param_clear();
	param_register("mem.weight", tensor_create_param_1d_f64(4, calloc(4, sizeof(double))));
	param_register("head.weight", tensor_create_param_1d_f64(4, calloc(4, sizeof(double))));
	param_load_data(0, saved, 4);
	param_load_data(1, saved, 4);
	cr_assert_eq(param_save(path), 0, "param_save");
	const double zero[] = {0.0, 0.0, 0.0, 0.0};
	param_load_data(0, zero, 4);
}

static double loaded_at(int i) {
	double out[4];
	tensor_to_doubles(param_tensor(0), out);
	return out[i];
}

static char* read_all(const char* path) {
	FILE* f = fopen(path, "rb");
	cr_assert(f != NULL, "open captured stderr");
	static char text[8192];
	size_t n = fread(text, 1, sizeof(text) - 1, f);
	text[n] = '\0';
	fclose(f);
	return text;
}

Test(safetensors_memory, refuses_when_the_f64_estimate_exceeds_the_limit) {
	char path[512], err_path[512];
	scratch_path(path, sizeof(path), "idrisml_mem_refuse.safetensors");
	scratch_path(err_path, sizeof(err_path), "idrisml_mem_refuse.stderr");
	save_then_zero(path);
	setenv("IDRISML_MEMORY_LIMIT_BYTES", "31", 1);
	cr_assert(freopen(err_path, "w", stderr) != NULL, "redirect stderr");

	int rc = param_load(path);
	int renamed_rc = param_load_renamed(path, 0, "mem.weight", "mem.weight", 1);
	fflush(stderr);
	const char* text = read_all(err_path);

#ifdef BACKEND_TAPE
	cr_assert_eq(rc, -7, "param_load over the limit: rc %d", rc);
	cr_assert_eq(renamed_rc, -7, "param_load_renamed over the limit: rc %d", renamed_rc);
	cr_assert(strstr(text, "estimated 0.00 GB (32 bytes)") != NULL,
	          "the message names the estimate: %s", text);
	cr_assert(strstr(text, "TAPE_DTYPE=F32") != NULL, "the message suggests F32: %s", text);
	cr_assert_float_eq(loaded_at(0), 0.0, 1e-12, "a refused load writes nothing");
#else
	cr_assert_eq(rc, 0, "only tape refuses: rc %d", rc);
	cr_assert_eq(renamed_rc, 0, "only tape refuses: rc %d", renamed_rc);
	cr_assert_float_eq(loaded_at(3), 4.0, 1e-12);
#endif
	remove(path);
	remove(err_path);
	param_clear();
}

Test(safetensors_memory, loads_when_the_f64_estimate_fits_the_limit) {
	char path[512];
	scratch_path(path, sizeof(path), "idrisml_mem_fits.safetensors");
	save_then_zero(path);
	setenv("IDRISML_MEMORY_LIMIT_BYTES", "32", 1);

	cr_assert_eq(param_load(path), 0, "param_load within the limit");
	for (int i = 0; i < 4; i++)
		cr_assert_float_eq(loaded_at(i), saved[i], 1e-12, "element %d", i);

	remove(path);
	param_clear();
}

/* The file holds 16 bytes of F32; a limit of 16 would let it through if
   the estimate counted the file's bytes rather than the F64 param's 32. */
Test(safetensors_memory, policy_cast_refuses_when_the_f64_estimate_exceeds_the_limit) {
	char path[512], err_path[512];
	scratch_path(path, sizeof(path), "idrisml_mem_policy_refuse.safetensors");
	scratch_path(err_path, sizeof(err_path), "idrisml_mem_policy_refuse.stderr");
	write_f32_then_register_f64(path);
	setenv("IDRISML_MEMORY_LIMIT_BYTES", "16", 1);
	cr_assert(freopen(err_path, "w", stderr) != NULL, "redirect stderr");

	int rc = param_load_with_policy(path, 1);
	fflush(stderr);
	const char* text = read_all(err_path);

#ifdef BACKEND_TAPE
	cr_assert_eq(rc, -7, "param_load_with_policy over the limit: rc %d", rc);
	cr_assert(strstr(text, "estimated 0.00 GB (32 bytes)") != NULL,
	          "the message names the F64 estimate: %s", text);
	cr_assert(strstr(text, "TAPE_DTYPE=F32") != NULL, "the message suggests F32: %s", text);
	cr_assert_float_eq(loaded_at(0), 0.0, 1e-12, "a refused load writes nothing");
#else
	cr_assert_eq(rc, 0, "only tape refuses: rc %d", rc);
	cr_assert_float_eq(loaded_at(3), 4.0, 1e-12);
#endif
	remove(path);
	remove(err_path);
	param_clear();
}

Test(safetensors_memory, policy_cast_loads_when_the_f64_estimate_fits_the_limit) {
	char path[512];
	scratch_path(path, sizeof(path), "idrisml_mem_policy_fits.safetensors");
	write_f32_then_register_f64(path);
	setenv("IDRISML_MEMORY_LIMIT_BYTES", "32", 1);

	cr_assert_eq(param_load_with_policy(path, 1), 0, "param_load_with_policy within the limit");
	for (int i = 0; i < 4; i++)
		cr_assert_float_eq(loaded_at(i), saved[i], 1e-12, "element %d", i);

	remove(path);
	param_clear();
}

Test(safetensors_memory, prefix_refuses_when_the_f64_estimate_exceeds_the_limit) {
	char path[512], err_path[512];
	scratch_path(path, sizeof(path), "idrisml_mem_prefix_refuse.safetensors");
	scratch_path(err_path, sizeof(err_path), "idrisml_mem_prefix_refuse.stderr");
	save_two_then_zero(path);
	setenv("IDRISML_MEMORY_LIMIT_BYTES", "31", 1);
	cr_assert(freopen(err_path, "w", stderr) != NULL, "redirect stderr");

	int rc = param_load_with_prefix(path, 0, "mem.");
	fflush(stderr);
	const char* text = read_all(err_path);

#ifdef BACKEND_TAPE
	cr_assert_eq(rc, -7, "param_load_with_prefix over the limit: rc %d", rc);
	cr_assert(strstr(text, "estimated 0.00 GB (32 bytes)") != NULL,
	          "the message names the estimate: %s", text);
	cr_assert(strstr(text, "TAPE_DTYPE=F32") != NULL, "the message suggests F32: %s", text);
	cr_assert_float_eq(loaded_at(0), 0.0, 1e-12, "a refused load writes nothing");
#else
	cr_assert_eq(rc, 0, "only tape refuses: rc %d", rc);
	cr_assert_float_eq(loaded_at(3), 4.0, 1e-12);
#endif
	remove(path);
	remove(err_path);
	param_clear();
}

/* 32 bytes fits `mem.weight` alone, not the 64 of the whole file. */
Test(safetensors_memory, prefix_loads_when_the_f64_estimate_fits_the_limit) {
	char path[512];
	scratch_path(path, sizeof(path), "idrisml_mem_prefix_fits.safetensors");
	save_two_then_zero(path);
	setenv("IDRISML_MEMORY_LIMIT_BYTES", "32", 1);

	cr_assert_eq(param_load_with_prefix(path, 0, "mem."), 0,
	             "param_load_with_prefix within the limit");
	for (int i = 0; i < 4; i++)
		cr_assert_float_eq(loaded_at(i), saved[i], 1e-12, "element %d", i);

	remove(path);
	param_clear();
}

/* MemTotal from /proc/meminfo in bytes, or 0 off Linux. */
static uint64_t machine_total_memory_bytes(void) {
	FILE* f = fopen("/proc/meminfo", "r");
	if (!f) return 0;
	unsigned long long kb = 0;
	char line[256];
	while (fgets(line, sizeof(line), f))
		if (strncmp(line, "MemTotal:", 9) == 0) {
			kb = strtoull(line + 9, NULL, 10);
			break;
		}
	fclose(f);
	return (uint64_t)kb * 1024;
}

static void assert_machine_figure(void) {
	uint64_t available = available_memory_bytes();
	cr_assert_gt(available, 0, "the machine reports some memory available");
	uint64_t total = machine_total_memory_bytes();
	if (total > 0)
		cr_assert_leq(available, total, "available %llu exceeds MemTotal %llu",
		              (unsigned long long)available, (unsigned long long)total);
}

Test(available_memory, without_an_override_is_the_machines_figure) {
	unsetenv("IDRISML_MEMORY_LIMIT_BYTES");
	assert_machine_figure();
}

Test(available_memory, an_unparsable_override_falls_back_to_the_machine) {
	setenv("IDRISML_MEMORY_LIMIT_BYTES", "abc", 1);
	assert_machine_figure();
}

Test(available_memory, an_empty_override_falls_back_to_the_machine) {
	setenv("IDRISML_MEMORY_LIMIT_BYTES", "", 1);
	assert_machine_figure();
}
