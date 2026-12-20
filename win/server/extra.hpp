// Force-included (after posix_win.hpp) in the server's own files.
#pragma once
#include <cstdlib>
#include <ctime>
#define STDERR_FILENO 2
#ifndef SIGBUS
#define SIGBUS 7    // never raised on Windows
#define SIGPIPE 13  // never raised on Windows
#endif
inline int setenv(const char *k, const char *v, int) { return _putenv_s(k, v); }
inline tm *localtime_r(const time_t *t, tm *o) { return localtime_s(o, t) == 0 ? o : nullptr; }
