/* Command-line front end of safetensors_convert_f32 (backend.h). */

#include "backend.h"
#include <stdio.h>

int main(int argc, char** argv) {
	if (argc != 3) {
		fprintf(stderr, "usage: %s <input.safetensors> <output.safetensors>\n", argv[0]);
		return 2;
	}
	int rc = safetensors_convert_f32(argv[1], argv[2]);
	if (rc != 0) {
		fprintf(stderr, "safetensors-to-f32: converting '%s' failed with code %d (see backend.h)\n",
		        argv[1], rc);
		return 1;
	}
	return 0;
}
