/* idrisml_init, the hook the Idris loader calls after opening a backend's
 * library: every backend reports itself usable with 1. */
#include <criterion/criterion.h>
#include "backend.h"

Test(backend_init, reports_usable) {
	cr_assert_eq(idrisml_init(), 1, "idrisml_init should return 1 (got %d)", idrisml_init());
}
