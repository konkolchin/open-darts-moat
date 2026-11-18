// Positive control for valgrind_check.py: a heap overrun that a working Valgrind Memcheck setup must report, with
// this file and line in the report.
// Built in the build job and loaded from the checked Python, under the command, preloads and suppressions of the
// model runs:
//   cc -g -O0 -fPIC -shared -o libvalgrind_canary.so helper_scripts/valgrind_canary.c
// The write goes through a volatile pointer at -O0, so the compiler can neither drop it nor move it, and the block
// is a plain malloc, which Memcheck tracks whatever the Python allocator does. The source line in the report is
// there only if Valgrind can read the debug info of the build.
#include <stdlib.h>

void valgrind_canary(void)
{
  volatile char *block = (volatile char *)malloc(8);
  block[8] = 1; // one byte past the block: "Invalid write of size 1"
  free((void *)block);
}
