/* MILC replay profile for encoders that retain distant length-three matches.
 * Compile the bundled implementation with its documented compile-time knob.
 * Namespace this translation unit only. Trees, checksum and allocator code
 * are shared with the standard encoder, whose bitstream must never change.
 */
#define TOO_FAR 32768
#define deflate_copyright milc_far_copyright
#define deflateInit_ milc_far_init
#define deflateInit2_ milc_far_init2
#define deflateSetDictionary milc_far_set_dictionary
#define deflateGetDictionary milc_far_get_dictionary
#define deflateResetKeep milc_far_reset_keep
#define deflateReset milc_far_reset
#define deflateSetHeader milc_far_set_header
#define deflatePending milc_far_pending
#define deflateUsed milc_far_used
#define deflatePrime milc_far_prime
#define deflateParams milc_far_params
#define deflateTune milc_far_tune
#define deflateBound milc_far_bound
#define deflate milc_far_deflate
#define deflateEnd milc_far_end
#define deflateCopy milc_far_copy
#include "../../zlib-1.3.1/deflate.c"
