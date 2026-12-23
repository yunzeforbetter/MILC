// Optional in-process codecs. No file I/O. The caller owns all input/output buffers.
#include <stdint.h>
#include <string.h>
#include <jxl/encode.h>
#include <jxl/decode.h>
#include <avif/avif.h>

// Width zero requests a reversible JPEG reconstruction stream.
size_t milc_jxl_encode(const uint8_t *src, size_t len, uint32_t w, uint32_t h,
                       float distance, uint8_t *out, size_t cap) {
    JxlEncoder *enc = JxlEncoderCreate(NULL);
    if (!enc) return 0;
    size_t used = 0, space = cap;
    JxlEncoderFrameSettings *frame = JxlEncoderFrameSettingsCreate(enc, NULL);
    if (!frame) goto done;
    if (!w) {
        if (JxlEncoderStoreJPEGMetadata(enc, JXL_TRUE) != JXL_ENC_SUCCESS ||
            JxlEncoderAddJPEGFrame(frame, src, len) != JXL_ENC_SUCCESS) goto done;
    } else {
        JxlBasicInfo info;
        JxlColorEncoding color;
        const JxlPixelFormat fmt = {3, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
        JxlEncoderInitBasicInfo(&info);
        info.xsize = w; info.ysize = h;
        info.bits_per_sample = 8;
        info.num_color_channels = 3;
        JxlColorEncodingSetToSRGB(&color, JXL_FALSE);
        if (JxlEncoderSetBasicInfo(enc, &info) != JXL_ENC_SUCCESS ||
            JxlEncoderSetColorEncoding(enc, &color) != JXL_ENC_SUCCESS ||
            JxlEncoderSetFrameDistance(frame, distance) != JXL_ENC_SUCCESS ||
            JxlEncoderAddImageFrame(frame, &fmt, src, len) != JXL_ENC_SUCCESS) goto done;
    }
    JxlEncoderCloseInput(enc);
    if (JxlEncoderProcessOutput(enc, &out, &space) == JXL_ENC_SUCCESS) used = cap-space;
done:
    JxlEncoderDestroy(enc);
    return used;
}

int milc_jxl_decode(const uint8_t *src, size_t len, uint32_t w, uint32_t h, uint8_t *out, size_t cap) {
    JxlDecoder *dec = JxlDecoderCreate(NULL);
    if (!dec) return 0;
    int ok = 0, bound = 0, seen = 0, got_info = 0;
    int events = JXL_DEC_BASIC_INFO | JXL_DEC_FULL_IMAGE;
    if (!w) events |= JXL_DEC_JPEG_RECONSTRUCTION;
    if (JxlDecoderSubscribeEvents(dec, events) != JXL_DEC_SUCCESS ||
        JxlDecoderSetInput(dec, src, len) != JXL_DEC_SUCCESS) goto done;
    JxlDecoderCloseInput(dec);
    for (;;) {
        JxlDecoderStatus s = JxlDecoderProcessInput(dec);
        if (s == JXL_DEC_BASIC_INFO) {
            JxlBasicInfo info;
            if (JxlDecoderGetBasicInfo(dec, &info) != JXL_DEC_SUCCESS || info.have_animation ||
                (uint64_t)info.xsize * info.ysize > 16777216u ||
                (w && (info.xsize != w || info.ysize != h || info.num_extra_channels))) break;
            got_info = 1;
        } else if (s == JXL_DEC_JPEG_RECONSTRUCTION && !w && !bound) {
            if (JxlDecoderSetJPEGBuffer(dec, out, cap) != JXL_DEC_SUCCESS) break;
            bound = 1;
        } else if (s == JXL_DEC_NEED_IMAGE_OUT_BUFFER && w && got_info && !bound) {
            const JxlPixelFormat fmt = {4, JXL_TYPE_UINT8, JXL_NATIVE_ENDIAN, 0};
            if (JxlDecoderSetImageOutBuffer(dec, &fmt, out, cap) != JXL_DEC_SUCCESS) break;
            bound = 1;
        } else if (s == JXL_DEC_FULL_IMAGE && !seen) {
            seen = 1;
        } else if (s == JXL_DEC_SUCCESS) {
            ok = got_info && bound && seen && (w || JxlDecoderReleaseJPEGBuffer(dec) == 0);
            break;
        } else break;
    }
done:
    JxlDecoderDestroy(dec);
    return ok;
}

// Apply the still-image IQ equivalence classes only to the bundled encoder.
// Other encoders or SDK revisions keep every probe.
int milc_avif_iq_steps(void) {
    char codecs[256] = {0};
    avifCodecVersions(codecs);
    return !strcmp(avifVersion(), "1.4.2") && !strcmp(codecs, "aom [enc/dec]:v3.14.1");
}

size_t milc_avif_encode(const uint8_t *src, uint32_t w, uint32_t h, int quality, int subsample, int speed, uint8_t *out, size_t cap) {
    avifImage *image = avifImageCreate(w,h,8,subsample ? AVIF_PIXEL_FORMAT_YUV420 : AVIF_PIXEL_FORMAT_YUV444);
    avifEncoder *enc = avifEncoderCreate();
    avifRWData data = AVIF_DATA_EMPTY;
    size_t used = 0;
    if (image && enc) {
        avifRGBImage rgb;
        image->colorPrimaries = AVIF_COLOR_PRIMARIES_BT709;
        image->transferCharacteristics = AVIF_TRANSFER_CHARACTERISTICS_SRGB;
        image->matrixCoefficients = AVIF_MATRIX_COEFFICIENTS_BT601;
        avifRGBImageSetDefaults(&rgb,image);
        rgb.format = AVIF_RGB_FORMAT_RGBA;
        rgb.ignoreAlpha = AVIF_TRUE;
        rgb.pixels = (uint8_t *)src;
        rgb.rowBytes = w*4;
        enc->maxThreads=1;
        enc->speed=speed;
        enc->quality=quality;
        if (avifImageRGBToYUV(image,&rgb)==AVIF_RESULT_OK &&
            avifEncoderWrite(enc,image,&data)==AVIF_RESULT_OK && data.size<=cap && data.size) {
            memcpy(out,data.data,data.size);
            used=data.size;
        }
    }
    avifRWDataFree(&data);
    if (enc) avifEncoderDestroy(enc);
    if (image) avifImageDestroy(image);
    return used;
}

int milc_avif_decode(const uint8_t *src, size_t len, uint32_t w, uint32_t h, uint8_t *out) {
    avifImage *image = avifImageCreateEmpty();
    avifDecoder *dec = avifDecoderCreate();
    int ok = 0;
    if (image && dec) {
        dec->maxThreads=1;
        dec->imageSizeLimit=w*h;
        dec->imageDimensionLimit=w>h?w:h;
        dec->imageCountLimit=1;
        dec->ignoreExif=AVIF_TRUE;
        dec->ignoreXMP=AVIF_TRUE;
        if (avifDecoderReadMemory(dec,image,src,len)==AVIF_RESULT_OK &&
            image->width==w && image->height==h && image->depth==8 && !image->alphaPlane) {
            avifRGBImage rgb;
            avifRGBImageSetDefaults(&rgb,image);
            rgb.format=AVIF_RGB_FORMAT_RGBA;
            rgb.pixels=out;
            rgb.rowBytes=w*4;
            ok=avifImageYUVToRGB(image,&rgb)==AVIF_RESULT_OK;
        }
    }
    if (dec) avifDecoderDestroy(dec);
    if (image) avifImageDestroy(image);
    return ok;
}
