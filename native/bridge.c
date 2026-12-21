// Linux little-endian ABI. The caller owns a connected, exclusive stream.
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <sys/socket.h>

int rcv_exchange(int fd, const unsigned char *buf, size_t len,
                 uint16_t *out, size_t capacity) {
    if (!buf || !out || len < 10 || buf[0] != 1 || buf[1]) return -EINVAL;
    size_t n = buf[2] + 256u * buf[3];
    if (len != 10 + n * 12 || capacity < n + 1) return -EINVAL;
    while (len) {
        ssize_t k = send(fd, buf, len, MSG_NOSIGNAL);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return k ? -errno : -EPIPE;
        buf += k;
        len -= k;
    }
    size_t used = 0;
    while (used < 2*(n+1)) {
        ssize_t k = recv(fd, (unsigned char *)out + used, 2*(n+1)-used, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return k ? -errno : -EPIPE;
        used += k;
        if (!(used % 2) && out[used/2-1] == UINT16_MAX) return (int)(used/2-1);
    }
    return -EPROTO;
}
