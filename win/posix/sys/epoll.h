#pragma once
#include <cstdint>
#define EPOLLIN 0x001u
#define EPOLLOUT 0x004u
#define EPOLLERR 0x008u
#define EPOLLHUP 0x010u
#define EPOLLRDHUP 0x2000u
#define EPOLL_CLOEXEC 0
#define EPOLL_CTL_ADD 1
#define EPOLL_CTL_DEL 2
#define EPOLL_CTL_MOD 3
union epoll_data_t { void *ptr; int fd; std::uint64_t u64; };
struct epoll_event { std::uint32_t events; epoll_data_t data; };
int epoll_create1(int);
int epoll_ctl(int, int op, int fd, epoll_event *);
int epoll_wait(int, epoll_event *, int max, int timeout_ms);  // one waiting thread, level-triggered
