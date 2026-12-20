/*
 * Writes an F32 copy of a safetensors file, streaming each tensor through
 * a fixed-size buffer so memory stays flat however large the checkpoint
 * or any one tensor is. Pure file I/O with no tensor handles or registry,
 * so it compiles once with no rename header, like safetensors_raw.c.
 */

#include "backend.h"
#include "cJSON.h"
#include "shared_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
               "SafeTensors requires little-endian platform");

/* The safetensors reference implementation refuses a larger header. */
#define HEADER_SIZE_MAX ((uint64_t)100000000)

/* Elements converted per read: the converter's whole data footprint is
   this many elements at the widest source width (8) plus the same count
   at F32 (4), 12 MiB, whatever the tensor sizes. */
#define CHUNK_ELEMENTS ((size_t)1 << 20)

#define F32_WIDTH ((size_t)4)

/* A tensor that is not floating point is copied byte for byte. */
typedef enum { SOURCE_COPY, SOURCE_F64, SOURCE_F32, SOURCE_BF16, SOURCE_F16 } SourceKind;

typedef struct {
	cJSON* entry;
	SourceKind kind;
	size_t in_start;
	size_t in_len;
	size_t out_len;
} ConvertEntry;

static SourceKind source_kind(const char* dtype) {
	if (strcmp(dtype, "F64") == 0) return SOURCE_F64;
	if (strcmp(dtype, "F32") == 0) return SOURCE_F32;
	if (strcmp(dtype, "BF16") == 0) return SOURCE_BF16;
	if (strcmp(dtype, "F16") == 0) return SOURCE_F16;
	return SOURCE_COPY;
}

static size_t source_width(SourceKind kind) {
	switch (kind) {
	case SOURCE_F64:
		return 8;
	case SOURCE_F32:
		return 4;
	case SOURCE_BF16:
	case SOURCE_F16:
		return 2;
	case SOURCE_COPY:
		return 1;
	}
	return 1;
}

static float element_to_f32(const uint8_t* src, SourceKind kind) {
	double d;
	float x;
	uint16_t h;
	switch (kind) {
	case SOURCE_F64:
		memcpy(&d, src, sizeof d);
		return (float)d;
	case SOURCE_F32:
		memcpy(&x, src, sizeof x);
		return x;
	case SOURCE_BF16:
		memcpy(&h, src, sizeof h);
		return (float)bf16_bits_to_double(h);
	case SOURCE_F16:
		memcpy(&h, src, sizeof h);
		return (float)f16_bits_to_double(h);
	case SOURCE_COPY:
		break;
	}
	return (float)src[0];
}

static int compare_in_start(const void* a, const void* b) {
	size_t x = ((const ConvertEntry*)a)->in_start;
	size_t y = ((const ConvertEntry*)b)->in_start;
	return (x > y) - (x < y);
}

static int parse_entry(cJSON* entry, ConvertEntry* out) {
	cJSON* dtype = cJSON_GetObjectItem(entry, "dtype");
	cJSON* shape = cJSON_GetObjectItem(entry, "shape");
	cJSON* offsets = cJSON_GetObjectItem(entry, "data_offsets");
	if (!cJSON_IsString(dtype) || !cJSON_IsArray(shape) || !cJSON_IsArray(offsets) ||
	    cJSON_GetArraySize(offsets) != 2)
		return -2;
	double start = cJSON_GetArrayItem(offsets, 0)->valuedouble;
	double end = cJSON_GetArrayItem(offsets, 1)->valuedouble;
	if (start < 0 || end < start) return -2;
	size_t numel = 1;
	cJSON* dim = NULL;
	cJSON_ArrayForEach(dim, shape) {
		if (!cJSON_IsNumber(dim) || dim->valuedouble < 0) return -2;
		size_t extent = (size_t)dim->valuedouble;
		if (extent != 0 && numel > SIZE_MAX / extent) return -2;
		numel *= extent;
	}
	out->entry = entry;
	out->in_start = (size_t)start;
	out->in_len = (size_t)end - (size_t)start;
	out->kind = source_kind(dtype->valuestring);
	if (out->kind == SOURCE_COPY) {
		out->out_len = out->in_len;
		return 0;
	}
	if (numel * source_width(out->kind) != out->in_len) return -2;
	out->out_len = numel * F32_WIDTH;
	return 0;
}

static int copy_bytes(FILE* in, FILE* out, size_t len, uint8_t* buf, size_t cap) {
	while (len > 0) {
		size_t step = len < cap ? len : cap;
		if (fread(buf, 1, step, in) != step) return -6;
		if (fwrite(buf, 1, step, out) != step) return -7;
		len -= step;
	}
	return 0;
}

static int convert_floats(FILE* in, FILE* out, const ConvertEntry* e, uint8_t* in_buf,
                          float* out_buf) {
	size_t width = source_width(e->kind);
	size_t remaining = e->in_len / width;
	while (remaining > 0) {
		size_t step = remaining < CHUNK_ELEMENTS ? remaining : CHUNK_ELEMENTS;
		if (fread(in_buf, width, step, in) != step) return -6;
		for (size_t i = 0; i < step; i++)
			out_buf[i] = element_to_f32(in_buf + i * width, e->kind);
		if (fwrite(out_buf, F32_WIDTH, step, out) != step) return -7;
		remaining -= step;
	}
	return 0;
}

/* Assigns each entry its output offsets in input data order and rewrites
   its header fields; refuses a layout whose F32 offsets cannot all be
   4-aligned without leaving a hole, which the format forbids. */
static int plan_output(ConvertEntry* entries, int n) {
	size_t cursor = 0;
	for (int k = 0; k < n; k++) {
		ConvertEntry* e = &entries[k];
		if (cursor % F32_WIDTH != 0) {
			fprintf(stderr, "safetensors_convert_f32: '%s' would start at unaligned offset %zu\n",
			        e->entry->string, cursor);
			return -5;
		}
		if (e->kind != SOURCE_COPY)
			cJSON_ReplaceItemInObject(e->entry, "dtype", cJSON_CreateString("F32"));
		cJSON* offsets = cJSON_CreateArray();
		cJSON_AddItemToArray(offsets, cJSON_CreateNumber((double)cursor));
		cJSON_AddItemToArray(offsets, cJSON_CreateNumber((double)(cursor + e->out_len)));
		cJSON_ReplaceItemInObject(e->entry, "data_offsets", offsets);
		cursor += e->out_len;
	}
	return 0;
}

static int write_header(FILE* out, cJSON* root) {
	char* json = cJSON_PrintUnformatted(root);
	if (!json) return -6;
	size_t len = strlen(json);
	uint64_t padded = (uint64_t)((len + 7) & ~(size_t)7);
	int rc = 0;
	if (fwrite(&padded, sizeof padded, 1, out) != 1 || fwrite(json, 1, len, out) != len) rc = -7;
	for (size_t p = len; rc == 0 && p < padded; p++)
		if (fputc(' ', out) == EOF) rc = -7;
	free(json);
	return rc;
}

static int write_data(FILE* in, FILE* out, long data_start, const ConvertEntry* entries, int n) {
	uint8_t* in_buf = (uint8_t*)malloc(CHUNK_ELEMENTS * 8);
	float* out_buf = (float*)malloc(CHUNK_ELEMENTS * F32_WIDTH);
	int rc = (in_buf && out_buf) ? 0 : -6;
	for (int k = 0; rc == 0 && k < n; k++) {
		const ConvertEntry* e = &entries[k];
		if (fseek(in, data_start + (long)e->in_start, SEEK_SET) != 0) {
			rc = -6;
			break;
		}
		rc = e->kind == SOURCE_COPY ? copy_bytes(in, out, e->in_len, in_buf, CHUNK_ELEMENTS * 8)
		                            : convert_floats(in, out, e, in_buf, out_buf);
	}
	free(in_buf);
	free(out_buf);
	return rc;
}

static int read_header(FILE* in, cJSON** root, long* data_start) {
	uint64_t header_size;
	if (fread(&header_size, sizeof header_size, 1, in) != 1 || header_size > HEADER_SIZE_MAX)
		return -2;
	char* json = (char*)malloc(header_size + 1);
	if (!json) return -6;
	if (fread(json, 1, header_size, in) != header_size) {
		free(json);
		return -2;
	}
	json[header_size] = '\0';
	*root = cJSON_Parse(json);
	free(json);
	*data_start = 8 + (long)header_size;
	return *root ? 0 : -2;
}

static int convert_open(FILE* in, FILE* out) {
	cJSON* root = NULL;
	long data_start = 0;
	int rc = read_header(in, &root, &data_start);
	if (rc != 0) return rc;
	if (!cJSON_IsObject(root)) {
		cJSON_Delete(root);
		return -2;
	}

	int n_all = cJSON_GetArraySize(root);
	ConvertEntry* entries = (ConvertEntry*)calloc((size_t)(n_all > 0 ? n_all : 1), sizeof *entries);
	if (!entries) {
		cJSON_Delete(root);
		return -6;
	}
	int n = 0;
	cJSON* entry = NULL;
	cJSON_ArrayForEach(entry, root) {
		if (strcmp(entry->string, "__metadata__") == 0) continue;
		if (n >= n_all) {
			rc = -2;
			break;
		}
		rc = parse_entry(entry, &entries[n]);
		if (rc != 0) break;
		n++;
	}
	if (rc == 0) {
		qsort(entries, (size_t)n, sizeof *entries, compare_in_start);
		rc = plan_output(entries, n);
	}
	if (rc == 0) rc = write_header(out, root);
	if (rc == 0) rc = write_data(in, out, data_start, entries, n);
	free(entries);
	cJSON_Delete(root);
	return rc;
}

/* See backend.h for the contract. */
int safetensors_convert_f32(const char* in_path, const char* out_path) {
	if (!in_path || !out_path) return -1;
	FILE* in = fopen(in_path, "rb");
	if (!in) return -1;
	size_t partial_cap = strlen(out_path) + sizeof ".partial";
	char* partial = (char*)malloc(partial_cap);
	if (!partial) {
		fclose(in);
		return -6;
	}
	snprintf(partial, partial_cap, "%s.partial", out_path);
	FILE* out = fopen(partial, "wb");
	int rc = out ? convert_open(in, out) : -7;
	fclose(in);
	if (out && fclose(out) != 0 && rc == 0) rc = -7;
	if (rc == 0 && rename(partial, out_path) != 0) rc = -7;
	if (rc != 0) remove(partial);
	free(partial);
	return rc;
}
