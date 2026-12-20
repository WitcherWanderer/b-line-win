#pragma once
#include <sys/socket.h>
#define INADDR_LOOPBACK 0x7f000001u
inline std::uint32_t htonl(std::uint32_t v) { return _byteswap_ulong(v); }
