// Linux little-endian ABI. The caller owns a connected, exclusive stream.
#include <errno.h>
#include <poll.h>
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

// Bidirectional fixed-length byte exchange for persistent cvextra workers.
// Uses poll() + non-blocking I/O to avoid socketpair deadlocks on large images.
int rcv_exchange_bytes(int fd, const unsigned char *in_buf, size_t in_len,
                       unsigned char *out_buf, size_t out_len) {
    if ((in_len && !in_buf) || (out_len && !out_buf)) return -EINVAL;
    size_t sent = 0;
    size_t recvd = 0;
    while (sent < in_len || recvd < out_len) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = 0;
        pfd.revents = 0;
        if (sent < in_len) pfd.events |= POLLOUT;
        if (recvd < out_len) pfd.events |= POLLIN;
        int rc = poll(&pfd, 1, -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (pfd.revents & POLLOUT) {
            ssize_t k = send(fd, in_buf + sent, in_len - sent, MSG_DONTWAIT | MSG_NOSIGNAL);
            if (k > 0) {
                sent += (size_t)k;
            } else if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return -errno;
            } else if (k == 0) {
                return -EPIPE;
            }
        }
        if (pfd.revents & (POLLIN | POLLHUP)) {
            ssize_t k = recv(fd, out_buf + recvd, out_len - recvd, MSG_DONTWAIT);
            if (k > 0) {
                recvd += (size_t)k;
            } else if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return -errno;
            } else if (k == 0) {
                return -EPIPE;
            }
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) {
            return -EIO;
        }
    }
    return 0;
}

// Zero-copy header + contiguous body bidirectional exchange for persistent cvextra workers.
int rcv_exchange_hdr_bytes(int fd,
                           const unsigned char *hdr, size_t hdr_len,
                           const unsigned char *body, size_t body_len,
                           unsigned char *out_buf, size_t out_len) {
    if ((hdr_len && !hdr) || (body_len && !body) || (out_len && !out_buf)) return -EINVAL;
    size_t total_in = hdr_len + body_len;
    size_t sent = 0;
    size_t recvd = 0;
    while (sent < total_in || recvd < out_len) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = 0;
        pfd.revents = 0;
        if (sent < total_in) pfd.events |= POLLOUT;
        if (recvd < out_len) pfd.events |= POLLIN;
        int rc = poll(&pfd, 1, -1);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (pfd.revents & POLLOUT) {
            const unsigned char *ptr;
            size_t chunk;
            if (sent < hdr_len) {
                ptr = hdr + sent;
                chunk = hdr_len - sent;
            } else {
                ptr = body + (sent - hdr_len);
                chunk = total_in - sent;
            }
            ssize_t k = send(fd, ptr, chunk, MSG_DONTWAIT | MSG_NOSIGNAL);
            if (k > 0) {
                sent += (size_t)k;
            } else if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return -errno;
            } else if (k == 0) {
                return -EPIPE;
            }
        }
        if (pfd.revents & (POLLIN | POLLHUP)) {
            ssize_t k = recv(fd, out_buf + recvd, out_len - recvd, MSG_DONTWAIT);
            if (k > 0) {
                recvd += (size_t)k;
            } else if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return -errno;
            } else if (k == 0) {
                return -EPIPE;
            }
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) {
            return -EIO;
        }
    }
    return 0;
}

// Receive exactly out_len bytes from fd (used after reading a variable-length response header).
int rcv_recv_exact(int fd, unsigned char *out_buf, size_t out_len) {
    if (out_len && !out_buf) return -EINVAL;
    size_t recvd = 0;
    while (recvd < out_len) {
        ssize_t k = recv(fd, out_buf + recvd, out_len - recvd, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return k ? -errno : -EPIPE;
        recvd += (size_t)k;
    }
    return 0;
}
