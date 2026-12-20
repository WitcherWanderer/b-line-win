#pragma once
int backtrace(void **, int);
void backtrace_symbols_fd(void *const *, int n, int fd);
