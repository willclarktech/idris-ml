/* torch-only Criterion suite for the decode profile (decode_profile.cpp):
 * one step bounded by tensor_perf_reset / tensor_perf_op_count, with a
 * tagged matmul and a tagged host read inside it, written as JSON. */

#include <criterion/criterion.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "backend.h"
#include "test_helpers.h"

#ifdef BACKEND_TORCH

void torch_decode_profile_finish(void);

static char* read_file(const char* path) {
	FILE* file = fopen(path, "r");
	cr_assert_not_null(file, "profile not written to %s", path);
	static char buffer[1 << 16];
	size_t n = fread(buffer, 1, sizeof(buffer) - 1, file);
	buffer[n] = '\0';
	fclose(file);
	return buffer;
}

static double number_after(const char* json, const char* key) {
	const char* at = strstr(json, key);
	cr_assert_not_null(at, "key %s missing from profile:\n%s", key, json);
	return strtod(at + strlen(key), NULL);
}

static void run_one_step(void) {
	double ad[] = {1.0, 2.0, 3.0, 4.0};
	double bd[] = {5.0, 6.0, 7.0, 8.0};
	TensorHandle a = mk2d(2, 2, ad, 0);
	TensorHandle b = mk2d(2, 2, bd, 0);
	tensor_perf_reset();
	TensorHandle c = tensor_mm(a, b);
	cr_assert_float_eq(tensor_item_1d(c, 0), 19.0, 1e-9, "mm [0,0]");
	(void)tensor_perf_op_count();
}

Test(torch_decode_profile, all_measures_cover_one_step) {
	char path[512];
	const char* tmp = getenv("TMPDIR");
	snprintf(path, sizeof(path), "%s/decode-profile-test-%d.json", tmp ? tmp : "/tmp", getpid());
	setenv("IDRISML_DECODE_PROFILE", "all", 1);
	setenv("IDRISML_DECODE_PROFILE_OUT", path, 1);
	run_one_step();
	torch_decode_profile_finish();
	const char* json = read_file(path);
	remove(path);

	cr_assert_not_null(strstr(json, "\"ops\": true, \"live\": true, \"rss\": true"),
	                   "measures not all on:\n%s", json);
	cr_assert_eq(number_after(json, "\"step\": "), 0, "first step index");
	cr_assert_eq(number_after(json, ", \"ops\": "), 1, "the step holds the one mm:\n%s", json);
	cr_assert_gt(number_after(json, "\"matmul\": "), 0, "matmul time not recorded:\n%s", json);
	cr_assert_gt(number_after(json, "\"sampling\": "), 0, "sampling time not recorded:\n%s", json);
	cr_assert_geq(number_after(json, "\"host_reads\": "), 1, "item read not counted:\n%s", json);
	cr_assert_eq(number_after(json, "\"live_peak\": ") - number_after(json, "\"live_begin\": "), 1,
	             "the mm output is the step's one new intermediate:\n%s", json);
	cr_assert_gt(number_after(json, "\"live_bytes_end\": "), 0, "live bytes:\n%s", json);
	cr_assert_gt(number_after(json, "\"resident_bytes_end\": "), 0, "resident memory:\n%s", json);
	cr_assert_gt(number_after(json, "\"resident_peak_bytes\": "), 0, "resident peak:\n%s", json);
}

Test(torch_decode_profile, off_by_default_writes_nothing) {
	char path[512];
	const char* tmp = getenv("TMPDIR");
	snprintf(path, sizeof(path), "%s/decode-profile-off-%d.json", tmp ? tmp : "/tmp", getpid());
	unsetenv("IDRISML_DECODE_PROFILE");
	setenv("IDRISML_DECODE_PROFILE_OUT", path, 1);
	run_one_step();
	torch_decode_profile_finish();
	FILE* file = fopen(path, "r");
	if (file != NULL) {
		fclose(file);
		remove(path);
	}
	cr_assert_null(file, "a profile was written with IDRISML_DECODE_PROFILE unset");
}

#endif
