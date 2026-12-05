#include "io.h"

// TODO: Include tinyexr.h (with TINYEXR_IMPLEMENTATION) and stb_image_write.h

std::vector<std::string> list_exr_frames(const std::string& dir) {
    // TODO: Scan directory for .exr files and sort lexicographically
    (void)dir;
    return {};
}

bool load_exr(const std::string& path, Image& out) {
    // TODO: Load linear float32 RGB image via LoadEXR
    (void)path;
    (void)out;
    return false;
}

bool VideoReader::open(const std::string& path, int width, int height) {
    // TODO: popen ffmpeg decoding HDR video (PQ/HLG -> linear rgb f32le)
    (void)path;
    w = width;
    h = height;
    return false;
}

bool VideoReader::read_frame(Image& out) {
    // TODO: fread w * h * 3 floats from pipe
    (void)out;
    return false;
}

void VideoReader::close() {
    if (pipe) {
        pclose(pipe);
        pipe = nullptr;
    }
}

bool VideoWriter::open(const std::string& path, int width, int height, float fps) {
    // TODO: popen ffmpeg encoding raw rgb24 -> h264 mp4
    (void)path;
    (void)fps;
    w = width;
    h = height;
    return false;
}

bool VideoWriter::write_frame(const uint8_t* rgb8) {
    // TODO: fwrite w * h * 3 bytes to pipe
    (void)rgb8;
    return false;
}

void VideoWriter::close() {
    if (pipe) {
        pclose(pipe);
        pipe = nullptr;
    }
}

Image make_synthetic_frame(int frame_idx, int w, int h) {
    // TODO: Generate synthetic HDR scene (high dynamic range gradient + moving bright disk +
    //       oscillating light + hard scene cut) to verify global & local temporal behavior
    (void)frame_idx;
    Image img;
    img.w = w;
    img.h = h;
    img.rgb.assign(static_cast<size_t>(w) * h * 3, 0.0f);
    return img;
}
