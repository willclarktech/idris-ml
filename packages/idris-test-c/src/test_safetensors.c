/* SafeTensors serialization round-trip — Criterion port.
 *
 * Carried over from the previous standalone main() program at
 * packages/backends/test_safetensors.c. The 4 logical groups
 * (basic round-trip, optimizer state, raw bytes reader,
 * inference-dtype + i64-exact under BACKEND_TORCH) are now
 * Test() cases under the `safetensors` suite, folding into
 * the unified `test-unit-backend` Criterion run via the
 * CRITERION_BACKEND_TEST_SRCS auto-discovery glob.
 *
 * Each Test() forks a fresh process — param_clear() at entry
 * is defensive (the global registry is reset by the fork) but
 * also matches the original main()'s setup.
 */
#include <criterion/criterion.h>
#include "backend.h"
#include "test_helpers.h"
#include "shared_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <sys/resource.h>

#define ASSERT_NEAR(msg, got, expected, tol)                                                       \
	do {                                                                                           \
		double _an_got = (got);                                                                    \
		double _an_exp = (expected);                                                               \
		cr_assert_float_eq(_an_got, _an_exp, (tol), "%s: got %.6f expected %.6f", msg, _an_got,    \
		                   _an_exp);                                                               \
	} while (0)

#define ASSERT_TRUE(msg, cond) cr_assert((cond), "%s", msg)

#define ASSERT_I64_EQ(msg, got, expected)                                                          \
	do {                                                                                           \
		int64_t _aieq_got = (got);                                                                 \
		int64_t _aieq_exp = (expected);                                                            \
		cr_assert_eq(_aieq_got, _aieq_exp, "%s: got %lld expected %lld", msg,                      \
		             (long long)_aieq_got, (long long)_aieq_exp);                                  \
	} while (0)

Test(safetensors, round_trip_basic) {
	param_clear();

	/* Create a 2D param [2, 3] */
	double w_data[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
	double* w_buf = tensor_alloc_doubles(6);
	for (int i = 0; i < 6; i++)
		w_buf[i] = w_data[i];
	TensorHandle w = tensor_create_param_2d_f64(2, 3, w_buf);
	param_register("weights", w);

	/* Create a 1D param [2] */
	double b_data[] = {10.0, 20.0};
	double* b_buf = tensor_alloc_doubles(2);
	for (int i = 0; i < 2; i++)
		b_buf[i] = b_data[i];
	TensorHandle b = tensor_create_param_1d_f64(2, b_buf);
	param_register("biases", b);

	ASSERT_TRUE("param_count == 2", param_count() == 2);

	/* Verify initial values */
	{
		double* buf = (double*)malloc(6 * sizeof(double));
		tensor_to_doubles(param_tensor(0), buf);
		ASSERT_NEAR("initial w[0]", buf[0], 1.0, 1e-15);
		ASSERT_NEAR("initial w[5]", buf[5], 6.0, 1e-15);
		free(buf);
	}

	/* Save */
	char path[512];
	test_tmp_path(path, sizeof path, "idrisml_test.safetensors");
	int rc = param_save(path);
	ASSERT_TRUE("param_save returns 0", rc == 0);

	/* Check file */
	FILE* f = fopen(path, "rb");
	ASSERT_TRUE("file exists", f != NULL);
	if (f) {
		fseek(f, 0, SEEK_END);
		long sz = ftell(f);
		fclose(f);
		ASSERT_TRUE("file size > 8", sz > 8);
	}

	/* Corrupt param data to zeros */
	double zeros6[6] = {0};
	param_load_data(0, zeros6, 6);
	double zeros2[2] = {0};
	param_load_data(1, zeros2, 2);
	{
		double* buf = (double*)malloc(6 * sizeof(double));
		tensor_to_doubles(param_tensor(0), buf);
		ASSERT_NEAR("corrupted w[0]", buf[0], 0.0, 1e-15);
		ASSERT_NEAR("corrupted w[5]", buf[5], 0.0, 1e-15);
		free(buf);
	}

	/* Load back */
	rc = param_load(path);
	ASSERT_TRUE("param_load returns 0", rc == 0);

	/* Verify restored values */
	{
		double* buf = (double*)malloc(6 * sizeof(double));
		tensor_to_doubles(param_tensor(0), buf);
		for (int i = 0; i < 6; i++) {
			char msg[64];
			snprintf(msg, sizeof(msg), "restored w[%d]", i);
			ASSERT_NEAR(msg, buf[i], w_data[i], 1e-15);
		}
		free(buf);
	}
	{
		double* buf = (double*)malloc(2 * sizeof(double));
		tensor_to_doubles(param_tensor(1), buf);
		ASSERT_NEAR("restored b[0]", buf[0], b_data[0], 1e-15);
		ASSERT_NEAR("restored b[1]", buf[1], b_data[1], 1e-15);
		free(buf);
	}

	remove(path);
	param_clear();
}

Test(safetensors, optimizer_state_round_trip) {
	param_clear();

	/* Re-create the [2, 3] + [2] param pair the round-trip exercise uses. */
	double w_data[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
	double* w_buf = tensor_alloc_doubles(6);
	for (int i = 0; i < 6; i++)
		w_buf[i] = w_data[i];
	TensorHandle w = tensor_create_param_2d_f64(2, 3, w_buf);
	param_register("weights", w);

	double b_data[] = {10.0, 20.0};
	double* b_buf = tensor_alloc_doubles(2);
	for (int i = 0; i < 2; i++)
		b_buf[i] = b_data[i];
	TensorHandle b = tensor_create_param_1d_f64(2, b_buf);
	param_register("biases", b);

	/* Create an Adam optimizer and run a few steps to populate buffers */
	OptimizerHandle opt = optimizer_create_adam(0.001, 0.9, 0.999, 1e-8);

	{
		/* sum(w*w) — sum-of-squares, portable across backends (torch's
		   tensor_dot requires 1-D, and param 0 is 2-D [2,3]). */
		TensorHandle loss = tensor_sum(tensor_mul(param_tensor(0), param_tensor(0)));
		tensor_backward(loss);
		optimizer_step(opt);

		loss = tensor_sum(tensor_mul(param_tensor(0), param_tensor(0)));
		tensor_backward(loss);
		optimizer_step(opt);
	}

	/* Read back optimizer state */
	double meta[9];
	optimizer_get_meta(opt, meta);
	ASSERT_NEAR("opt type", meta[0], 2.0, 1e-15); /* Adam=2 */
	ASSERT_NEAR("opt lr", meta[1], 0.001, 1e-15);
	ASSERT_NEAR("opt step", meta[8], 2.0, 1e-15); /* 2 steps */

	double m_buf[6], v_buf[6];
	optimizer_get_m(opt, 0, m_buf);
	optimizer_get_v(opt, 0, v_buf);
	ASSERT_TRUE("m[0] != 0 (populated)", m_buf[0] != 0.0);
	ASSERT_TRUE("v[0] != 0 (populated)", v_buf[0] != 0.0);

	/* Save optimizer state */
	char opt_path[512];
	test_tmp_path(opt_path, sizeof opt_path, "idrisml_test.optimizer.safetensors");
	int orc = optimizer_save(opt, opt_path);
	ASSERT_TRUE("optimizer_save returns 0", orc == 0);

	/* Create a fresh optimizer and load state */
	OptimizerHandle opt2 = optimizer_create_adam(0.1, 0.5, 0.5, 0.1); /* different params */
	orc = optimizer_load(opt2, opt_path);
	ASSERT_TRUE("optimizer_load returns 0", orc == 0);

	/* Verify restored meta */
	double meta2[9];
	optimizer_get_meta(opt2, meta2);
	ASSERT_NEAR("restored opt type", meta2[0], 2.0, 1e-15);
	ASSERT_NEAR("restored opt lr", meta2[1], 0.001, 1e-15);
	ASSERT_NEAR("restored opt step", meta2[8], 2.0, 1e-15);

	/* Verify restored buffers */
	double m_buf2[6], v_buf2[6];
	optimizer_get_m(opt2, 0, m_buf2);
	optimizer_get_v(opt2, 0, v_buf2);
	for (int i = 0; i < 6; i++) {
		char msg[64];
		snprintf(msg, sizeof(msg), "restored opt m[%d]", i);
		ASSERT_NEAR(msg, m_buf2[i], m_buf[i], 1e-15);
		snprintf(msg, sizeof(msg), "restored opt v[%d]", i);
		ASSERT_NEAR(msg, v_buf2[i], v_buf[i], 1e-15);
	}

	remove(opt_path);
	optimizer_free(opt);
	optimizer_free(opt2);
	param_clear();
}

/* Raw on-disk bytes reader — used by HfBitNet's packed-uint8 ternary
 * load (no dtype interpretation, the caller knows the layout). The
 * test saves a 1D F64 tensor, then asks for the raw bytes back and
 * verifies byte-exact equality with the original doubles' memory
 * representation. */
Test(safetensors, raw_bytes_reader) {
	param_clear();

	/* Distinct double values whose 8-byte little-endian encodings
	   are unique — catches off-by-one offset bugs. */
	double src[] = {1.0, -2.0, 0.5, 3.14159265358979, -0.0};
	int n = (int)(sizeof(src) / sizeof(src[0]));
	size_t byte_len = (size_t)n * sizeof(double);

	double* buf = tensor_alloc_doubles(n);
	for (int i = 0; i < n; i++)
		buf[i] = src[i];
	TensorHandle t = tensor_create_param_1d_f64(n, buf);
	param_register("raw_test_tensor", t);
	param_register("other_tensor", tensor_create_param_1d_f64(2, tensor_alloc_doubles(2)));

	char path[512];
	test_tmp_path(path, sizeof path, "idrisml_raw_bytes.safetensors");
	ASSERT_TRUE("raw: param_save returns 0", param_save(path) == 0);

	/* Happy path — read into a sufficient buffer. */
	uint8_t out[256] = {0xCC}; /* sentinel — must overwrite first byte_len */
	int64_t got = safetensors_read_raw_bytes(path, "raw_test_tensor", out, sizeof(out));
	ASSERT_I64_EQ("raw: returned byte count", got, (int64_t)byte_len);
	/* Round-trip: bytes match the source doubles' memory. */
	int bytes_match = (memcmp(out, src, byte_len) == 0);
	ASSERT_TRUE("raw: bytes byte-exact match source", bytes_match);

	/* Reading the second tensor must work too (offset isn't 0). */
	uint8_t out2[64] = {0xCC};
	int64_t got2 = safetensors_read_raw_bytes(path, "other_tensor", out2, sizeof(out2));
	ASSERT_I64_EQ("raw: second-tensor byte count", got2, (int64_t)(2 * sizeof(double)));

	/* Negative — missing key returns negative. */
	int64_t miss = safetensors_read_raw_bytes(path, "nope_no_such_key", out, sizeof(out));
	ASSERT_TRUE("raw: missing key returns negative", miss < 0);

	/* Negative — out_cap too small returns negative. */
	int64_t small = safetensors_read_raw_bytes(path, "raw_test_tensor", out, byte_len - 1);
	ASSERT_TRUE("raw: out_cap too small returns negative", small < 0);

	/* Negative — bogus file path. */
	char missing_raw[512];
	test_tmp_path(missing_raw, sizeof missing_raw, "no-such-file-zzz.st");
	int64_t bogus = safetensors_read_raw_bytes(missing_raw, "raw_test_tensor", out, sizeof(out));
	ASSERT_TRUE("raw: missing file returns negative", bogus < 0);

	remove(path);
	param_clear();
}

/* ================================================================
   Typed load error codes
   ================================================================
   param_load_core distinguishes failure modes by return code so the
   Idris-side Checkpoint.load can surface a typed LoadError:
     -1 open failure          -2 malformed file (header/JSON)
     -3 dtype mismatch        -4 element-count mismatch
     -5 unsupported on-disk dtype
     -6 data read / alloc failure
   Per-entry errors are first-error-wins (set-if-zero); the
   registry-miss skip stays a NON-error — the warm-start path
   (loadModelPrefix backbone + fresh head) depends on it. */

/* Write a minimal safetensors container: 8-byte LE header size,
   JSON header, raw data section. */
static void write_st_file(const char* path, const char* json, const void* data, size_t data_len) {
	FILE* f = fopen(path, "wb");
	cr_assert(f != NULL, "write_st_file: cannot open '%s'", path);
	uint64_t hs = (uint64_t)strlen(json);
	cr_assert(fwrite(&hs, sizeof(hs), 1, f) == 1, "write_st_file: header size");
	cr_assert(fwrite(json, 1, hs, f) == hs, "write_st_file: header");
	if (data_len > 0) cr_assert(fwrite(data, 1, data_len, f) == data_len, "write_st_file: data");
	fclose(f);
}

static TensorHandle mk_param_f64(int n, const double* vals) {
	double* buf = tensor_alloc_doubles(n);
	for (int i = 0; i < n; i++)
		buf[i] = vals[i];
	return tensor_create_param_1d_f64(n, buf);
}

Test(safetensors, load_typed_error_codes) {
	param_clear();
	const double v3[] = {1.0, 2.0, 3.0};
	const double v4[] = {0.0, 0.0, 0.0, 0.0};

	/* -1: open failure */
	char missing_param[512];
	test_tmp_path(missing_param, sizeof missing_param, "idrisml-no-such-file.safetensors");
	cr_assert_eq(param_load(missing_param), -1,
	             "missing file must return -1");

	/* -2: malformed — unparseable JSON header */
	char p_bad[512];
	test_tmp_path(p_bad, sizeof p_bad, "idrisml_ec_badjson.safetensors");
	write_st_file(p_bad, "this is not json at all!!", NULL, 0);
	cr_assert_eq(param_load(p_bad), -2, "garbage JSON header must return -2");

	/* -2: malformed — file shorter than the 8-byte size prelude */
	char p_tiny[512];
	test_tmp_path(p_tiny, sizeof p_tiny, "idrisml_ec_tiny.safetensors");
	FILE* tf = fopen(p_tiny, "wb");
	cr_assert(tf != NULL, "open tiny file");
	fwrite("AB", 1, 2, tf);
	fclose(tf);
	cr_assert_eq(param_load(p_tiny), -2, "truncated size prelude must return -2");

	/* Good file: ec_w as F64 [3]. */
	param_register("ec_w", mk_param_f64(3, v3));
	char p_good[512];
	test_tmp_path(p_good, sizeof p_good, "idrisml_ec_good.safetensors");
	cr_assert_eq(param_save(p_good), 0, "param_save of the good file");

	/* -3: dtype gate — same name re-registered as F32 (dtag 14). */
	param_clear();
	{
		double* b32 = tensor_alloc_doubles(3);
		for (int i = 0; i < 3; i++)
			b32[i] = 0.0;
		param_register("ec_w", tensor_create_param_1d_streamed(3, b32, 0, 14));
	}
	cr_assert_eq(param_load(p_good), -3, "dtype mismatch without allow_cast must return -3");
	cr_assert_eq(param_load_with_policy(p_good, 1), 0, "allow_cast=1 lifts the dtype gate");

	/* -4: element-count mismatch — same name, F64, numel 4 vs file's 3. */
	param_clear();
	param_register("ec_w", mk_param_f64(4, v4));
	cr_assert_eq(param_load(p_good), -4, "element-count mismatch must return -4");

	/* -5: unsupported on-disk dtype. */
	param_clear();
	param_register("ec_w", mk_param_f64(3, v3));
	char p_baddt[512];
	test_tmp_path(p_baddt, sizeof p_baddt, "idrisml_ec_baddtype.safetensors");
	uint8_t zeros24[24] = {0};
	write_st_file(p_baddt, "{\"ec_w\":{\"dtype\":\"Q4\",\"shape\":[3],\"data_offsets\":[0,24]}}",
	              zeros24, 24);
	cr_assert_eq(param_load(p_baddt), -5, "unsupported on-disk dtype must return -5");

	/* -6: data section truncated below data_offsets' claim. */
	char p_trunc[512];
	test_tmp_path(p_trunc, sizeof p_trunc, "idrisml_ec_trunc.safetensors");
	write_st_file(p_trunc, "{\"ec_w\":{\"dtype\":\"F64\",\"shape\":[3],\"data_offsets\":[0,24]}}",
	              zeros24, 8);
	cr_assert_eq(param_load(p_trunc), -6, "short data read must return -6");

	remove(p_bad);
	remove(p_tiny);
	remove(p_good);
	remove(p_baddt);
	remove(p_trunc);
	param_clear();
}

Test(safetensors, load_first_error_wins) {
	param_clear();
	const double v2[] = {1.0, 2.0};
	const double v3[] = {0.0, 0.0, 0.0};

	/* Save ec_a + ec_b (file order follows registry order). */
	param_register("ec_a", mk_param_f64(2, v2));
	param_register("ec_b", mk_param_f64(2, v2));
	char path[512];
	test_tmp_path(path, sizeof path, "idrisml_ec_two.safetensors");
	cr_assert_eq(param_save(path), 0, "param_save of the two-entry file");

	/* Re-register: ec_a dtype-mismatched (F32), ec_b count-mismatched. */
	param_clear();
	{
		double* b32 = tensor_alloc_doubles(2);
		b32[0] = 0.0;
		b32[1] = 0.0;
		param_register("ec_a", tensor_create_param_1d_streamed(2, b32, 0, 14));
	}
	param_register("ec_b", mk_param_f64(3, v3));
	cr_assert_eq(param_load(path), -3,
	             "first error (ec_a dtype, -3) must win over ec_b's count error (-4)");

	remove(path);
	param_clear();
}

Test(safetensors, load_registry_miss_is_not_error) {
	param_clear();
	const double v2[] = {7.0, 8.0};

	param_register("ec_solo", mk_param_f64(2, v2));
	char path[512];
	test_tmp_path(path, sizeof path, "idrisml_ec_solo.safetensors");
	cr_assert_eq(param_save(path), 0, "param_save of the solo file");

	/* A registry that lacks the file's key: skip, not an error. */
	param_clear();
	param_register("ec_other", mk_param_f64(2, v2));
	cr_assert_eq(param_load(path), 0, "registry-miss skip must stay rc 0 (warm-start path)");

	remove(path);
	param_clear();
}

#ifdef BACKEND_TORCH
/* Inference-dtype create via the unified dtag-dispatch symbol.
   Canonical kind-major dtag layout (see backend_torch/training/dtype_dispatch.cpp
   `st_for_dtag`):
     1=Bool, 4=U8, 8=I8, 9=I16, 10=I32, 11=I64,
     13=F16, 14=F32, 15=F64, 17=BF16
   The per-dtype create symbols were retired in the Phase 1 unification. */

/* Save -> zero -> load round-trip for one inference dtype. `data` holds
   values that are exactly representable in the dtype, so the restored
   values must match bit-for-bit (the create call already quantized). */
static void dtype_roundtrip(const char* label, const char* expect_dtype, TensorHandle h,
                            double* data, int n) {
	char msg[80];
	param_clear();
	param_register(label, h);

	snprintf(msg, sizeof(msg), "%s: on-disk dtype is %s", label, expect_dtype);
	ASSERT_TRUE(msg, strcmp(tensor_dtype_name(param_tensor(0)), expect_dtype) == 0);

	char path[512];
	test_tmp_path(path, sizeof path, "idrisml_test_dtype.safetensors");
	snprintf(msg, sizeof(msg), "%s: param_save returns 0", label);
	ASSERT_TRUE(msg, param_save(path) == 0);

	double* zeros = (double*)calloc(n, sizeof(double));
	param_load_data(0, zeros, n);
	free(zeros);

	snprintf(msg, sizeof(msg), "%s: param_load returns 0", label);
	ASSERT_TRUE(msg, param_load(path) == 0);

	double* got = (double*)malloc(n * sizeof(double));
	tensor_to_doubles(param_tensor(0), got);
	for (int i = 0; i < n; i++) {
		snprintf(msg, sizeof(msg), "%s: restored [%d]", label, i);
		ASSERT_NEAR(msg, got[i], data[i], 1e-9);
	}
	free(got);
	remove(path);
	param_clear();
}

Test(safetensors, inference_dtype_round_trip) {
	/* Exactly representable in bf16/f16/i32: small ints + simple binary
	   fractions (1.5 = 1.1b, 256 = 2^8, -0.5 = -2^-1). */
	double fdata[] = {1.0, -2.0, 1.5, 256.0, -0.5, 0.0};
	int fn = 6;
	double idata[] = {1.0, -2.0, 3.0, 1000.0, -42.0, 0.0};
	int in = 6;

	double* b1 = tensor_alloc_doubles(fn);
	for (int i = 0; i < fn; i++)
		b1[i] = fdata[i];
	dtype_roundtrip("w_bf16", "BF16", tensor_create_1d_streamed(fn, b1, 0, 0, 17), fdata, fn);

	double* b2 = tensor_alloc_doubles(fn);
	for (int i = 0; i < fn; i++)
		b2[i] = fdata[i];
	dtype_roundtrip("w_f16", "F16", tensor_create_1d_streamed(fn, b2, 0, 0, 13), fdata, fn);

	double* b3 = tensor_alloc_doubles(in);
	for (int i = 0; i < in; i++)
		b3[i] = idata[i];
	dtype_roundtrip("w_i32", "I32", tensor_create_1d_streamed(in, b3, 0, 0, 10), idata, in);
}

/* >2^53 I64 round-trip — exact-i64 path test. The lingua-franca double
   path used by save/load before this row was closed rounded any int64
   magnitude above 2^53. The byte-level extractor + loader bypass the
   double pivot so every i64 bit pattern survives the file write/read
   round-trip. Test seeds via `param_load_data_int64` (byte-exact),
   saves, zeros via the same loader, loads, reads back via
   `tensor_to_int64`. */
Test(safetensors, i64_exact_round_trip) {
	/* Mix of small + >2^53 values. 2^53 = 0x20000000000000.
	   0x4000000000000001 = 2^62 + 1 — needs all 63 mantissa+exponent
	   bits to round-trip; falls strictly outside double's 53-bit
	   precision. */
	int64_t big_pos = (int64_t)0x4000000000000001LL;    /* 2^62 + 1 */
	int64_t big_neg = -((int64_t)0x4000000000000001LL); /* -(2^62 + 1) */
	int64_t mid = ((int64_t)1 << 53) + 1;               /* 2^53 + 1 */
	int64_t mid_neg = -(((int64_t)1 << 53) + 1);
	int64_t seed_i64[] = {big_pos, big_neg, mid, mid_neg, 0LL, 1LL, -1LL, 42LL};
	int n = 8;

	param_clear();

	/* Bootstrap an I64 tensor via the streamed creator (dtag=7); the
	   values from the double buffer are placeholders — we overwrite
	   byte-exact via param_load_data_int64 below. */
	double* placeholder = tensor_alloc_doubles(n);
	for (int i = 0; i < n; i++)
		placeholder[i] = 0.0;
	TensorHandle h = tensor_create_1d_streamed(n, placeholder, 0, 0, /*dtag=I64*/ 11);
	param_register("w_i64_big", h);

	ASSERT_TRUE("w_i64_big: on-disk dtype is I64",
	            strcmp(tensor_dtype_name(param_tensor(0)), "I64") == 0);

	/* Seed byte-exact via the new loader. */
	param_load_data_int64(0, seed_i64, n);

	/* Sanity: the extractor reads back the same bits. */
	int64_t pre[8];
	tensor_to_int64(param_tensor(0), pre);
	for (int i = 0; i < n; i++) {
		char msg[80];
		snprintf(msg, sizeof(msg), "w_i64_big: pre-save [%d]", i);
		ASSERT_I64_EQ(msg, pre[i], seed_i64[i]);
	}

	/* Round-trip through file. */
	char path[512];
	test_tmp_path(path, sizeof path, "idrisml_test_i64_exact.safetensors");
	ASSERT_TRUE("w_i64_big: param_save returns 0", param_save(path) == 0);

	/* Zero via the same loader (also exercises param_load_data_int64). */
	int64_t zeros[8] = {0};
	param_load_data_int64(0, zeros, n);
	int64_t after_zero[8];
	tensor_to_int64(param_tensor(0), after_zero);
	ASSERT_I64_EQ("w_i64_big: zeroed pre-load", after_zero[0], 0LL);

	ASSERT_TRUE("w_i64_big: param_load returns 0", param_load(path) == 0);

	/* The headline assertion: every value survives bit-exactly. */
	int64_t got[8];
	tensor_to_int64(param_tensor(0), got);
	for (int i = 0; i < n; i++) {
		char msg[80];
		snprintf(msg, sizeof(msg), "w_i64_big: restored [%d]", i);
		ASSERT_I64_EQ(msg, got[i], seed_i64[i]);
	}

	remove(path);
	param_clear();
}
#endif /* BACKEND_TORCH */

/* ================================================================
   F32 checkpoint converter
   ================================================================ */

typedef struct {
	char* json;
	long data_start;
} StHeader;

static StHeader read_st_header(FILE* f) {
	cr_assert(f != NULL, "converted: file opened");
	uint64_t hs = 0;
	cr_assert(fread(&hs, sizeof hs, 1, f) == 1, "converted: header size");
	char* json = (char*)malloc(hs + 1);
	cr_assert(json != NULL);
	cr_assert(fread(json, 1, hs, f) == hs, "converted: header");
	json[hs] = '\0';
	return (StHeader){json, 8 + (long)hs};
}

/* Pulls `"name":{...,"data_offsets":[start,end]}` out of a header written
   by cJSON_PrintUnformatted, whose key order the converter keeps. */
static void entry_offsets(const char* json, const char* name, long* start, long* end) {
	char key[128];
	snprintf(key, sizeof key, "\"%s\":", name);
	const char* at = strstr(json, key);
	cr_assert(at != NULL, "converted header lacks '%s'", name);
	const char* offsets = strstr(at, "\"data_offsets\":[");
	cr_assert(offsets != NULL, "'%s' has no data_offsets", name);
	cr_assert(sscanf(offsets, "\"data_offsets\":[%ld,%ld]", start, end) == 2);
}

static void read_f32_at(FILE* f, long pos, float* out, size_t n) {
	cr_assert(f != NULL, "converted: file opened");
	cr_assert(fseek(f, pos, SEEK_SET) == 0);
	cr_assert(fread(out, sizeof(float), n, f) == n, "converted: tensor bytes");
}

Test(safetensors, convert_f32_widens_bf16_and_aligns) {
	/* "odd" (3 BF16 = 6 bytes) comes first so a converter that kept BF16
	   or wrote an unpadded header would put "bias" off a 4-byte boundary. */
	const double odd_vals[] = {1.5, -0.375, 3.0e38};
	const double bias_vals[] = {0.1, -2.75, 1.0e-3, 65504.0, -0.0};
	uint16_t data[8];
	for (int i = 0; i < 3; i++)
		data[i] = double_to_bf16_bits(odd_vals[i]);
	for (int i = 0; i < 5; i++)
		data[3 + i] = double_to_bf16_bits(bias_vals[i]);
	const char* json = "{\"__metadata__\":{\"format\":\"pt\"},"
	                   "\"odd\":{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":[0,6]},"
	                   "\"bias\":{\"dtype\":\"BF16\",\"shape\":[1,5],\"data_offsets\":[6,16]}}";
	char in_path[512], out_path[512];
	test_tmp_path(in_path, sizeof in_path, "idrisml_convert_in.safetensors");
	test_tmp_path(out_path, sizeof out_path, "idrisml_convert_out.safetensors");
	write_st_file(in_path, json, data, sizeof data);

	cr_assert_eq(safetensors_convert_f32(in_path, out_path), 0, "convert returns 0");

	FILE* f = fopen(out_path, "rb");
	cr_assert(f != NULL, "converted file exists");
	StHeader h = read_st_header(f);
	cr_assert(strstr(h.json, "BF16") == NULL, "no BF16 left: %s", h.json);
	cr_assert(strstr(h.json, "\"format\":\"pt\"") != NULL, "metadata kept: %s", h.json);
	cr_assert(strstr(h.json, "\"odd\"") < strstr(h.json, "\"bias\""), "order kept: %s", h.json);
	cr_assert(strstr(h.json, "\"shape\":[1,5]") != NULL, "shape kept: %s", h.json);

	long odd_start, odd_end, bias_start, bias_end;
	entry_offsets(h.json, "odd", &odd_start, &odd_end);
	entry_offsets(h.json, "bias", &bias_start, &bias_end);
	cr_assert_eq(odd_end - odd_start, 12, "odd spans 3 F32");
	cr_assert_eq(bias_end - bias_start, 20, "bias spans 5 F32");
	cr_assert_eq((h.data_start + odd_start) % 4, 0, "odd 4-aligned at %ld",
	             h.data_start + odd_start);
	cr_assert_eq((h.data_start + bias_start) % 4, 0, "bias 4-aligned at %ld",
	             h.data_start + bias_start);

	float odd[3], bias[5];
	read_f32_at(f, h.data_start + odd_start, odd, 3);
	read_f32_at(f, h.data_start + bias_start, bias, 5);
	for (int i = 0; i < 3; i++)
		cr_assert_eq((double)odd[i], bf16_bits_to_double(data[i]), "odd[%d]: %g", i,
		             (double)odd[i]);
	for (int i = 0; i < 5; i++)
		cr_assert_eq((double)bias[i], bf16_bits_to_double(data[3 + i]), "bias[%d]: %g", i,
		             (double)bias[i]);
	fclose(f);
	free(h.json);
	remove(in_path);
	remove(out_path);
}

static long peak_rss_kib(void) {
	struct rusage usage;
	cr_assert(getrusage(RUSAGE_SELF, &usage) == 0);
#ifdef __APPLE__
	return usage.ru_maxrss / 1024;
#else
	return usage.ru_maxrss;
#endif
}

/* Four BF16 tensors of 8 Mi elements each: one at F32 is 32 MiB, so a
   converter that held a whole tensor (or the checkpoint) would raise the
   peak by more than that. The input is written in 64 KiB pieces so the
   test's own memory stays below the bound. */
Test(safetensors, convert_f32_memory_below_largest_tensor) {
	enum { TENSORS = 4 };
	const size_t numel = (size_t)8 << 20;
	char json[1024];
	int len = snprintf(json, sizeof json, "{");
	for (int t = 0; t < TENSORS; t++)
		len += snprintf(json + len, sizeof json - (size_t)len,
		                "%s\"w%d\":{\"dtype\":\"BF16\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}",
		                t ? "," : "", t, numel, (size_t)t * numel * 2, (size_t)(t + 1) * numel * 2);
	snprintf(json + len, sizeof json - (size_t)len, "}");

	char in_path[512], out_path[512];
	test_tmp_path(in_path, sizeof in_path, "idrisml_convert_big_in.safetensors");
	test_tmp_path(out_path, sizeof out_path, "idrisml_convert_big_out.safetensors");
	FILE* f = fopen(in_path, "wb");
	cr_assert(f != NULL);
	uint64_t hs = (uint64_t)strlen(json);
	cr_assert(fwrite(&hs, sizeof hs, 1, f) == 1 && fwrite(json, 1, hs, f) == hs);
	static uint16_t piece[32768];
	for (size_t i = 0; i < 32768; i++)
		piece[i] = double_to_bf16_bits((double)(i % 251) - 125.0);
	for (size_t written = 0; written < TENSORS * numel; written += 32768)
		cr_assert(fwrite(piece, sizeof piece, 1, f) == 1);
	fclose(f);

	long before = peak_rss_kib();
	cr_assert_eq(safetensors_convert_f32(in_path, out_path), 0, "convert returns 0");
	long grown = peak_rss_kib() - before;
	long largest_f32_kib = (long)(numel * 4 / 1024);
	cr_assert_lt(grown, largest_f32_kib, "peak grew %ld KiB, largest tensor at F32 is %ld KiB",
	             grown, largest_f32_kib);

	FILE* out = fopen(out_path, "rb");
	cr_assert(out != NULL);
	StHeader h = read_st_header(out);
	long start, end;
	entry_offsets(h.json, "w3", &start, &end);
	cr_assert_eq(end - start, (long)(numel * 4), "w3 spans its F32 bytes");
	float last;
	read_f32_at(out, h.data_start + end - 4, &last, 1);
	cr_assert_eq((double)last, bf16_bits_to_double(piece[32767]), "w3 last element: %g",
	             (double)last);
	fclose(out);
	free(h.json);
	remove(in_path);
	remove(out_path);
}

Test(safetensors, convert_f32_refuses_unalignable_layout) {
	const uint8_t data[3 + 4] = {1, 2, 3, 0, 0, 0x80, 0x3f};
	const char* json = "{\"mask\":{\"dtype\":\"U8\",\"shape\":[3],\"data_offsets\":[0,3]},"
	                   "\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[3,7]}}";
	char in_path[512], out_path[512];
	test_tmp_path(in_path, sizeof in_path, "idrisml_convert_u8_in.safetensors");
	test_tmp_path(out_path, sizeof out_path, "idrisml_convert_u8_out.safetensors");
	write_st_file(in_path, json, data, sizeof data);
	cr_assert_eq(safetensors_convert_f32(in_path, out_path), -5, "unalignable layout returns -5");
	FILE* left = fopen(out_path, "rb");
	if (left) fclose(left);
	cr_assert(left == NULL, "no output left behind");
	remove(in_path);
}
