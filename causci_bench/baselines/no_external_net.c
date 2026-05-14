/* LD_PRELOAD shim: deny TCP/UDP connect() to anything except loopback.
 * Allows codex -> LM Studio (127.0.0.1:1234) but blocks any other network
 * access from codex's child processes (curl/wget/python urllib/etc).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int (*connect_t)(int, const struct sockaddr*, socklen_t);

static int is_v6_loopback(const struct sockaddr_in6 *a) {
    const unsigned char *b = a->sin6_addr.s6_addr;
    for (int i = 0; i < 15; i++) if (b[i] != 0) return 0;
    return b[15] == 1;
}

static int is_v4mapped_loopback(const struct sockaddr_in6 *a) {
    /* ::ffff:127.0.0.0/8 */
    const unsigned char *b = a->sin6_addr.s6_addr;
    return b[0]==0 && b[1]==0 && b[2]==0 && b[3]==0 && b[4]==0 && b[5]==0 &&
           b[6]==0 && b[7]==0 && b[8]==0 && b[9]==0 && b[10]==0xff && b[11]==0xff &&
           b[12] == 127;
}

int connect(int sockfd, const struct sockaddr *addr, socklen_t addrlen) {
    static connect_t real = NULL;
    if (!real) real = (connect_t)dlsym(RTLD_NEXT, "connect");
    if (!addr) return real(sockfd, addr, addrlen);

    int verbose = getenv("NO_NET_VERBOSE") != NULL;

    if (addr->sa_family == AF_INET) {
        const struct sockaddr_in *a = (const struct sockaddr_in*)addr;
        uint32_t ip = ntohl(a->sin_addr.s_addr);
        if ((ip & 0xff000000) == 0x7f000000) {  /* 127.0.0.0/8 */
            return real(sockfd, addr, addrlen);
        }
        if (verbose) fprintf(stderr, "[no_net] blocked v4 connect to %u.%u.%u.%u\n",
                             (ip>>24)&0xff,(ip>>16)&0xff,(ip>>8)&0xff,ip&0xff);
        errno = ENETUNREACH;
        return -1;
    }
    if (addr->sa_family == AF_INET6) {
        const struct sockaddr_in6 *a = (const struct sockaddr_in6*)addr;
        if (is_v6_loopback(a) || is_v4mapped_loopback(a)) {
            return real(sockfd, addr, addrlen);
        }
        if (verbose) fprintf(stderr, "[no_net] blocked v6 connect\n");
        errno = ENETUNREACH;
        return -1;
    }
    /* AF_UNIX and others: allow */
    return real(sockfd, addr, addrlen);
}
