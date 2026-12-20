#pragma once
#define EFD_NONBLOCK 1
#define EFD_CLOEXEC 2
int eventfd(unsigned, int);
