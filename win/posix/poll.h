#pragma once
#define POLLIN 0x1
#define POLLOUT 0x4
using nfds_t = unsigned long;
struct pollfd { int fd; short events, revents; };
int xen_poll1(int fd, int in, int out, int timeout_ms);  // > 0 ready (an error counts: the next call reports it), 0 timeout, < 0 error
inline int poll(pollfd *p, nfds_t, int ms) {  // one descriptor
  const int r = xen_poll1(p->fd, p->events & POLLIN, p->events & POLLOUT, ms);
  p->revents = r > 0 ? p->events : 0;
  return r;
}
