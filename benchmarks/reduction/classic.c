/* Use the same zlib as the MILC PNG reader. Stop at the first differing prefix. */
#include <string.h>
#include "zlib.h"

#ifdef _WIN32
__declspec(dllexport)
#endif
int png_compress(const unsigned char *src, unsigned n, int level, int strategy,
                 unsigned char *dest, unsigned capacity,
                 const unsigned char *expected, unsigned size) {
    z_stream s = {0};
    if (deflateInit2(&s, level, Z_DEFLATED, 15, 8, strategy) != Z_OK) return -1;
    s.next_in = (Bytef *)src;
    s.avail_in = n;
    int result = -1;
    while (s.total_out < capacity) {
        unsigned start = (unsigned)s.total_out;
        unsigned room = capacity - start;
        s.next_out = dest + start;
        s.avail_out = room < 4096 ? room : 4096;
        int status = deflate(&s, Z_FINISH);
        if (expected && (s.total_out > size ||
                memcmp(dest + start, expected + start, s.total_out - start))) {
            result = 0;
            break;
        }
        if (status == Z_STREAM_END) {
            result = (int)s.total_out;
            break;
        }
        if (status != Z_OK || s.total_out == start) break;
    }
    deflateEnd(&s);
    return result;
}
