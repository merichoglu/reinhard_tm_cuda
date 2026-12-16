#include "common.h"
#include "io.h"
#include "reinhard_cpu.h"
#ifndef NO_CUDA
#include "reinhard_cuda.h"
#endif

#ifdef USE_VIEWER
#include <GLFW/glfw3.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Global: return "global";
        case Mode::GlobalTemporal: return "global_temporal";
        case Mode::Local: return "local";
        case Mode::LocalTemporal: return "local_temporal";
    }
    return "unknown";
}

static bool ends_with(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) {
        return false;
    }
    return s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static double compute_flicker(const std::vector<uint8_t>& prev, const std::vector<uint8_t>& curr) {
    if (prev.size() != curr.size() || prev.empty()) {
        return 0.0;
    }
    size_t pixels = prev.size() / 3;
    double sum = 0.0;
    for (size_t i = 0; i < pixels; ++i) {
        double y0 = 0.2126 * prev[i * 3 + 0] + 0.7152 * prev[i * 3 + 1] + 0.0722 * prev[i * 3 + 2];
        double y1 = 0.2126 * curr[i * 3 + 0] + 0.7152 * curr[i * 3 + 1] + 0.0722 * curr[i * 3 + 2];
        sum += std::fabs(y1 - y0);
    }
    return sum / static_cast<double>(pixels);
}

struct FrameSource {
    enum class Kind { Synthetic, ExrList, Video };
    Kind kind = Kind::Synthetic;
    std::vector<std::string> exr_files;
    VideoReader reader;
    int index = 0;
    int max_frames = 0;
    int syn_w = 1280;
    int syn_h = 720;
    float fps = 24.0f;

    bool open(const std::string& input, int limit_frames, int sw, int sh) {
        index = 0;
        syn_w = sw;
        syn_h = sh;

        if (input == "synthetic") {
            kind = Kind::Synthetic;
            max_frames = (limit_frames > 0) ? limit_frames : 120;
            return true;
        }

        if (fs::is_directory(input)) {
            kind = Kind::ExrList;
            exr_files = list_exr_frames(input);
            if (exr_files.empty()) {
                std::cerr << "No .exr files found in " << input << "\n";
                return false;
            }
            max_frames = static_cast<int>(exr_files.size());
            if (limit_frames > 0 && limit_frames < max_frames) {
                max_frames = limit_frames;
            }
            return true;
        }

        if (ends_with(input, ".exr") || ends_with(input, ".EXR")) {
            kind = Kind::ExrList;
            exr_files.push_back(input);
            max_frames = 1;
            return true;
        }

        kind = Kind::Video;
        if (!reader.open(input)) {
            return false;
        }
        fps = reader.info.fps;
        max_frames = limit_frames;
        return true;
    }

    bool next(Image& frame) {
        if (max_frames > 0 && index >= max_frames) {
            return false;
        }
        bool ok = false;
        if (kind == Kind::Synthetic) {
            frame = make_synthetic_frame(index, syn_w, syn_h);
            ok = true;
        } else if (kind == Kind::ExrList) {
            ok = load_exr(exr_files[index], frame);
        } else {
            ok = reader.read_frame(frame);
        }
        if (ok) {
            ++index;
        }
        return ok;
    }

    void close() {
        reader.close();
    }
};

static void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " -i <exr_dir|video|synthetic> [options]\n"
        << "  -o <out.mp4|out.png>  Output video or single PNG frame\n"
        << "  --mode <0..3>         0:global 1:global_t 2:local 3:local_t (default 3)\n"
        << "  --cpu | --cuda        Backend selection\n"
        << "  --frames <N>          Max frames to process (default 120 for synthetic)\n"
        << "  --size <W> <H>        Synthetic frame resolution (default 1280 720)\n"
        << "  --fps <F>             Frame rate override (default 24 or probed video fps)\n"
        << "  --key <val>           Key value a (default 0.18)\n"
        << "  --phi <val>           Sharpening phi (default 8.0)\n"
        << "  --eps <val>           Local threshold eps (default 0.05)\n"
        << "  --sat <val>           Color saturation (default 0.8)\n"
        << "  --tau <val>           Temporal smoothing time constant in sec (default 0.5)\n"
        << "  --scales <N>          Number of Gaussian scales (default 8)\n"
        << "  --csv <path>          Save per-frame metrics to CSV\n"
        << "  --split               Render temporal OFF (left) vs ON (right)\n"
        << "  --verify              Compare CPU and CUDA outputs frame-by-frame\n"
        << "  --bench               Benchmark CPU vs CUDA timing and speedup\n"
        << "  --live                Live GLFW playback (requires make viewer)\n";
}

int main(int argc, char** argv) {
    std::string input = "synthetic";
    std::string output;
    std::string csv_path;
    Params p;
    int max_frames = 0;
    int syn_w = 1280;
    int syn_h = 720;
    bool fps_override = false;
    bool split_mode = false;
    bool verify_mode = false;
    bool bench_mode = false;
    bool live_mode = false;

#ifdef NO_CUDA
    bool use_cuda = false;
#else
    bool use_cuda = true;
#endif

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "-h") || (arg == "--help")) {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-i" && i + 1 < argc) {
            input = argv[++i];
        } else if (arg == "-o" && i + 1 < argc) {
            output = argv[++i];
        } else if (arg == "--mode" && i + 1 < argc) {
            int m = std::atoi(argv[++i]);
            if (m < 0 || m > 3) {
                std::cerr << "Invalid --mode (expected 0..3)\n";
                return 1;
            }
            p.mode = static_cast<Mode>(m);
        } else if (arg == "--cpu") {
            use_cuda = false;
        } else if (arg == "--cuda") {
            use_cuda = true;
        } else if (arg == "--frames" && i + 1 < argc) {
            max_frames = std::atoi(argv[++i]);
        } else if (arg == "--size" && i + 2 < argc) {
            syn_w = std::atoi(argv[++i]);
            syn_h = std::atoi(argv[++i]);
        } else if (arg == "--fps" && i + 1 < argc) {
            p.fps = static_cast<float>(std::atof(argv[++i]));
            fps_override = true;
        } else if (arg == "--key" && i + 1 < argc) {
            p.key = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--phi" && i + 1 < argc) {
            p.phi = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--eps" && i + 1 < argc) {
            p.eps = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--sat" && i + 1 < argc) {
            p.sat = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--tau" && i + 1 < argc) {
            p.tau = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--scales" && i + 1 < argc) {
            p.num_scales = std::atoi(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--split") {
            split_mode = true;
        } else if (arg == "--verify") {
            verify_mode = true;
        } else if (arg == "--bench") {
            bench_mode = true;
        } else if (arg == "--live") {
            live_mode = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

#ifdef NO_CUDA
    if (use_cuda || verify_mode || bench_mode) {
        std::cerr << "Built with -DNO_CUDA. Compile with `make cuda` on a GPU machine for CUDA/verify/bench.\n";
        return 1;
    }
#endif

    FrameSource src;
    if (!src.open(input, max_frames, syn_w, syn_h)) {
        return 1;
    }
    if (!fps_override) {
        p.fps = src.fps;
    }

#ifndef NO_CUDA
    if (verify_mode) {
        ReinhardCPU cpu;
        ReinhardCUDA gpu;
        Image frame;
        int count = 0;
        int max_diff = 0;
        double sum_diff = 0.0;
        size_t total_vals = 0;

        while (src.next(frame)) {
            size_t bytes = static_cast<size_t>(frame.w) * frame.h * 3;
            std::vector<uint8_t> out_cpu(bytes);
            std::vector<uint8_t> out_gpu(bytes);
            FrameStats s_cpu, s_gpu;

            cpu.process(frame, p, out_cpu.data(), s_cpu);
            gpu.process(frame, p, out_gpu.data(), s_gpu);

            for (size_t i = 0; i < bytes; ++i) {
                int d = std::abs(static_cast<int>(out_cpu[i]) - static_cast<int>(out_gpu[i]));
                if (d > max_diff) {
                    max_diff = d;
                }
                sum_diff += d;
            }
            total_vals += bytes;
            ++count;
        }

        double mean_diff = (total_vals > 0) ? (sum_diff / static_cast<double>(total_vals)) : 0.0;
        std::cout << "Verify (" << mode_name(p.mode) << ", " << count << " frames): "
                  << "max_diff=" << max_diff << " mean_diff=" << std::fixed << std::setprecision(5) << mean_diff << "\n";
        src.close();
        return (max_diff <= 2) ? 0 : 1;
    }

    if (bench_mode) {
        ReinhardCPU cpu;
        ReinhardCUDA gpu;
        Image frame;
        double cpu_tot = 0.0, cpu_g = 0.0;
        double gpu_tot = 0.0, gpu_g = 0.0;
        int count = 0;
        int gpu_count = 0;

        while (src.next(frame)) {
            size_t bytes = static_cast<size_t>(frame.w) * frame.h * 3;
            std::vector<uint8_t> out_cpu(bytes);
            std::vector<uint8_t> out_gpu(bytes);
            FrameStats s_cpu, s_gpu;

            cpu.process(frame, p, out_cpu.data(), s_cpu);
            gpu.process(frame, p, out_gpu.data(), s_gpu);

            cpu_tot += s_cpu.ms_total;
            cpu_g += s_cpu.ms_gauss;
            /* Skip frame 0 on GPU so one-time buffer allocation does not skew steady-state FPS. */
            if (count > 0 || src.max_frames == 1) {
                gpu_tot += s_gpu.ms_total;
                gpu_g += s_gpu.ms_gauss;
                ++gpu_count;
            }
            ++count;
        }

        if (count > 0 && gpu_count > 0) {
            double avg_cpu = cpu_tot / count;
            double avg_cpu_g = cpu_g / count;
            double avg_gpu = gpu_tot / gpu_count;
            double avg_gpu_g = gpu_g / gpu_count;

            std::cout << std::fixed << std::setprecision(2);
            std::cout << "Benchmark (" << mode_name(p.mode) << ", " << count << " frames)\n";
            std::cout << "  CPU total:    " << avg_cpu << " ms (" << (1000.0 / avg_cpu) << " FPS), gauss: " << avg_cpu_g << " ms\n";
            std::cout << "  GPU total:    " << avg_gpu << " ms (" << (1000.0 / avg_gpu) << " FPS), gauss: " << avg_gpu_g << " ms\n";
            std::cout << "  Speedup:      " << (avg_cpu / avg_gpu) << "x total";
            if (avg_gpu_g > 0.0) {
                std::cout << ", " << (avg_cpu_g / avg_gpu_g) << "x gauss";
            }
            std::cout << "\n";
        }
        src.close();
        return 0;
    }
#endif

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        if (!csv) {
            std::cerr << "Could not open CSV output: " << csv_path << "\n";
            return 1;
        }
        csv << "frame,lw_avg,lw_smooth,ms_total,ms_gauss,flicker\n";
    }

    ReinhardCPU cpu_a, cpu_b;
#ifndef NO_CUDA
    ReinhardCUDA gpu_a, gpu_b;
#endif

    VideoWriter writer;
    bool writer_open = false;
    bool png_out = ends_with(output, ".png");

#ifdef USE_VIEWER
    GLFWwindow* window = nullptr;
    unsigned int tex_id = 0;
#else
    if (live_mode) {
        std::cerr << "Built without viewer support. Compile with `make viewer`.\n";
        return 1;
    }
#endif

    Image frame;
    std::vector<uint8_t> out_a, out_b, out_split, prev_out;
    double sum_ms = 0.0, sum_gauss = 0.0, sum_flicker = 0.0;
    int processed = 0;

    while (src.next(frame)) {
        size_t bytes = static_cast<size_t>(frame.w) * frame.h * 3;
        out_a.resize(bytes);

#ifdef USE_VIEWER
        if (live_mode && !window) {
            if (!glfwInit()) {
                std::cerr << "glfwInit failed\n";
                return 1;
            }
            window = glfwCreateWindow(frame.w, frame.h, "Reinhard Tone Mapping", nullptr, nullptr);
            if (!window) {
                glfwTerminate();
                return 1;
            }
            glfwMakeContextCurrent(window);
            glGenTextures(1, &tex_id);
            glBindTexture(GL_TEXTURE_2D, tex_id);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, frame.w, frame.h, 0, GL_RGB, GL_UNSIGNED_BYTE, nullptr);
        }
        if (live_mode && window) {
            if (glfwWindowShouldClose(window) ||
                glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS ||
                glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) {
                break;
            }
            if (glfwGetKey(window, GLFW_KEY_0) == GLFW_PRESS) { p.mode = Mode::Global; }
            if (glfwGetKey(window, GLFW_KEY_1) == GLFW_PRESS) { p.mode = Mode::GlobalTemporal; }
            if (glfwGetKey(window, GLFW_KEY_2) == GLFW_PRESS) { p.mode = Mode::Local; }
            if (glfwGetKey(window, GLFW_KEY_3) == GLFW_PRESS) { p.mode = Mode::LocalTemporal; }
        }
        auto frame_t0 = std::chrono::steady_clock::now();
#endif

        FrameStats stats;
        stats.frame = processed;

        if (!split_mode) {
            if (use_cuda) {
#ifndef NO_CUDA
                gpu_a.process(frame, p, out_a.data(), stats);
#endif
            } else {
                cpu_a.process(frame, p, out_a.data(), stats);
            }
        } else {
            out_b.resize(bytes);
            out_split.resize(bytes);
            Params p_off = p;
            Params p_on = p;
            bool is_local = (p.mode == Mode::Local || p.mode == Mode::LocalTemporal);
            p_off.mode = is_local ? Mode::Local : Mode::Global;
            p_on.mode = is_local ? Mode::LocalTemporal : Mode::GlobalTemporal;

            FrameStats stats_off;
            if (use_cuda) {
#ifndef NO_CUDA
                gpu_a.process(frame, p_off, out_a.data(), stats_off);
                gpu_b.process(frame, p_on, out_b.data(), stats);
#endif
            } else {
                cpu_a.process(frame, p_off, out_a.data(), stats_off);
                cpu_b.process(frame, p_on, out_b.data(), stats);
            }

            int mid = frame.w / 2;
            for (int y = 0; y < frame.h; ++y) {
                size_t row = static_cast<size_t>(y) * frame.w * 3;
                std::memcpy(&out_split[row], &out_a[row], static_cast<size_t>(mid) * 3);
                std::memcpy(&out_split[row + mid * 3], &out_b[row + mid * 3], static_cast<size_t>(frame.w - mid) * 3);
                if (mid > 0 && mid < frame.w) {
                    out_split[row + mid * 3 + 0] = 255;
                    out_split[row + mid * 3 + 1] = 255;
                    out_split[row + mid * 3 + 2] = 255;
                }
            }
        }

        const std::vector<uint8_t>& final_out = split_mode ? out_split : out_a;
        stats.flicker = compute_flicker(prev_out, final_out);
        prev_out = final_out;

        if (!output.empty()) {
            if (png_out) {
                if (processed == 0) {
                    save_png(output, frame.w, frame.h, final_out.data());
                }
            } else {
                if (!writer_open) {
                    if (!writer.open(output, frame.w, frame.h, p.fps)) {
                        std::cerr << "Failed to open video writer: " << output << "\n";
                        return 1;
                    }
                    writer_open = true;
                }
                writer.write_frame(final_out.data());
            }
        }

        if (csv.is_open()) {
            csv << stats.frame << ","
                << stats.lw_avg << ","
                << stats.lw_smooth << ","
                << stats.ms_total << ","
                << stats.ms_gauss << ","
                << stats.flicker << "\n";
        }

#ifdef USE_VIEWER
        if (live_mode && window) {
            glClear(GL_COLOR_BUFFER_BIT);
            glBindTexture(GL_TEXTURE_2D, tex_id);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, frame.w, frame.h, GL_RGB, GL_UNSIGNED_BYTE, final_out.data());

            glEnable(GL_TEXTURE_2D);
            glBegin(GL_QUADS);
            glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f, -1.0f);
            glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, -1.0f);
            glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, 1.0f);
            glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, 1.0f);
            glEnd();

            char title[128];
            std::snprintf(title, sizeof(title), "Reinhard [%s] | %.2f ms (%.1f FPS)",
                          mode_name(p.mode), stats.ms_total,
                          (stats.ms_total > 0.0) ? (1000.0 / stats.ms_total) : 0.0);
            glfwSetWindowTitle(window, title);

            glfwSwapBuffers(window);
            glfwPollEvents();

            double target_ms = 1000.0 / std::max(p.fps, 1.0f);
            double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - frame_t0).count();
            if (elapsed_ms < target_ms) {
                std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(target_ms - elapsed_ms));
            }
        }
#endif

        sum_ms += stats.ms_total;
        sum_gauss += stats.ms_gauss;
        if (processed > 0) {
            sum_flicker += stats.flicker;
        }
        ++processed;
    }

#ifdef USE_VIEWER
    if (window) {
        glDeleteTextures(1, &tex_id);
        glfwDestroyWindow(window);
        glfwTerminate();
    }
#endif

    writer.close();
    src.close();

    if (processed > 0) {
        double avg_ms = sum_ms / processed;
        double avg_gauss = sum_gauss / processed;
        double avg_flicker = (processed > 1) ? (sum_flicker / (processed - 1)) : 0.0;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Done (" << (use_cuda ? "CUDA" : "CPU") << ", " << mode_name(p.mode)
                  << ", " << processed << " frames): "
                  << avg_ms << " ms/frame (" << (1000.0 / avg_ms) << " FPS), "
                  << "gauss=" << avg_gauss << " ms, "
                  << "mean_flicker=" << std::setprecision(3) << avg_flicker << "\n";
    }

    return 0;
}
