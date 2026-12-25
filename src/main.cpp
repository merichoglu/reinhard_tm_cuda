#include "reinhard.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static double frame_flicker(const std::vector<uint8_t>& prev, const std::vector<uint8_t>& curr) {
    if (prev.size() != curr.size() || prev.empty()) return 0.0;
    size_t n = prev.size() / 3;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double y0 = 0.2126 * prev[i * 3 + 0] + 0.7152 * prev[i * 3 + 1] + 0.0722 * prev[i * 3 + 2];
        double y1 = 0.2126 * curr[i * 3 + 0] + 0.7152 * curr[i * 3 + 1] + 0.0722 * curr[i * 3 + 2];
        sum += std::fabs(y1 - y0);
    }
    return sum / static_cast<double>(n);
}

int main(int argc, char** argv) {
    std::string input, output, csv_path;
    Params p;
    int max_frames = 0;
    bool split = false, bench = false;
#ifdef NO_CUDA
    bool use_cuda = false;
#else
    bool use_cuda = true;
#endif

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-i" && i + 1 < argc) input = argv[++i];
        else if (a == "-o" && i + 1 < argc) output = argv[++i];
        else if ((a == "-m" || a == "--mode") && i + 1 < argc) p.mode = std::atoi(argv[++i]);
        else if (a == "--cpu") use_cuda = false;
        else if (a == "--cuda") use_cuda = true;
        else if (a == "--frames" && i + 1 < argc) max_frames = std::atoi(argv[++i]);
        else if (a == "--key" && i + 1 < argc) p.key = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "--split") split = true;
        else if (a == "--bench") bench = true;
        else {
            std::cerr << "Usage: " << argv[0]
                      << " -i <exr_dir|video> [-o out.mp4] [-m 0..3] [--cpu|--cuda] [--split] [--bench] [--csv f.csv] [--frames N] [--key a]\n";
            return 1;
        }
    }

    if (input.empty() || p.mode < 0 || p.mode > 3) {
        std::cerr << "Missing -i <input> or invalid mode (0..3)\n";
        return 1;
    }

#ifdef NO_CUDA
    if (use_cuda || bench) {
        std::cerr << "Built with -DNO_CUDA; build with `make cuda` on a GPU machine.\n";
        return 1;
    }
#endif

    bool is_exr = fs::is_directory(input);
    std::vector<std::string> exr_files;
    VideoReader reader;
    if (is_exr) {
        exr_files = list_exr(input);
        if (exr_files.empty()) {
            std::cerr << "No .exr files in " << input << "\n";
            return 1;
        }
    } else {
        if (!reader.open(input)) return 1;
        p.fps = reader.fps;
    }

    int idx = 0;
    auto next_frame = [&](Image& img) -> bool {
        if (max_frames > 0 && idx >= max_frames) return false;
        if (is_exr) {
            if (idx >= static_cast<int>(exr_files.size())) return false;
            return load_exr(exr_files[idx++], img);
        }
        ++idx;
        return reader.read(img);
    };

#ifndef NO_CUDA
    if (bench) {
        CPUState cst;
        CUDAState gst;
        Image img;
        double cpu_tot = 0.0, cpu_g = 0.0, gpu_tot = 0.0, gpu_g = 0.0;
        int n_cpu = 0, n_gpu = 0, max_diff = 0;

        while (next_frame(img)) {
            size_t bytes = static_cast<size_t>(img.w) * img.h * 3;
            std::vector<uint8_t> oc(bytes), og(bytes);
            Stats sc, sg;
            run_cpu(img, p, cst, oc.data(), sc);
            run_cuda(img, p, gst, og.data(), sg);

            for (size_t i = 0; i < bytes; ++i) {
                int d = std::abs(static_cast<int>(oc[i]) - static_cast<int>(og[i]));
                if (d > max_diff) max_diff = d;
            }
            cpu_tot += sc.ms_total;
            cpu_g += sc.ms_gauss;
            /* Skip frame 0 on GPU so one-time allocation does not skew FPS. */
            if (n_cpu > 0 || max_frames == 1) {
                gpu_tot += sg.ms_total;
                gpu_g += sg.ms_gauss;
                ++n_gpu;
            }
            ++n_cpu;
        }

        if (n_cpu > 0 && n_gpu > 0) {
            double ac = cpu_tot / n_cpu, acg = cpu_g / n_cpu;
            double ag = gpu_tot / n_gpu, agg = gpu_g / n_gpu;
            std::cout << std::fixed << std::setprecision(2)
                      << "Bench (mode " << p.mode << ", " << n_cpu << " frames, max_diff=" << max_diff << ")\n"
                      << "  CPU: " << ac << " ms (" << (1000.0 / ac) << " FPS), gauss=" << acg << " ms\n"
                      << "  GPU: " << ag << " ms (" << (1000.0 / ag) << " FPS), gauss=" << agg << " ms\n"
                      << "  Speedup: " << (ac / ag) << "x total";
            if (agg > 0.0) std::cout << ", " << (acg / agg) << "x gauss";
            std::cout << "\n";
        }
        free_cuda(gst);
        reader.close();
        return (max_diff <= 2) ? 0 : 1;
    }
#endif

    std::ofstream csv;
    if (!csv_path.empty()) {
        csv.open(csv_path);
        csv << "frame,lw_avg,lw_smooth,ms_total,ms_gauss,flicker\n";
    }

    CPUState cst_a, cst_b;
#ifndef NO_CUDA
    CUDAState gst_a, gst_b;
#endif
    VideoWriter writer;
    Image img;
    std::vector<uint8_t> out_a, out_b, out_split, prev_out;
    double sum_ms = 0.0, sum_g = 0.0, sum_fl = 0.0;
    int done = 0;

    while (next_frame(img)) {
        size_t bytes = static_cast<size_t>(img.w) * img.h * 3;
        out_a.resize(bytes);
        Stats st;

        if (!split) {
            if (use_cuda) {
#ifndef NO_CUDA
                run_cuda(img, p, gst_a, out_a.data(), st);
#endif
            } else {
                run_cpu(img, p, cst_a, out_a.data(), st);
            }
        } else {
            out_b.resize(bytes);
            out_split.resize(bytes);
            Params p_off = p, p_on = p;
            p_off.mode = (p.mode >= 2) ? 2 : 0;
            p_on.mode = (p.mode >= 2) ? 3 : 1;
            Stats st_off;
            if (use_cuda) {
#ifndef NO_CUDA
                run_cuda(img, p_off, gst_a, out_a.data(), st_off);
                run_cuda(img, p_on, gst_b, out_b.data(), st);
#endif
            } else {
                run_cpu(img, p_off, cst_a, out_a.data(), st_off);
                run_cpu(img, p_on, cst_b, out_b.data(), st);
            }
            int mid = img.w / 2;
            for (int y = 0; y < img.h; ++y) {
                size_t row = static_cast<size_t>(y) * img.w * 3;
                std::memcpy(&out_split[row], &out_a[row], static_cast<size_t>(mid) * 3);
                std::memcpy(&out_split[row + mid * 3], &out_b[row + mid * 3], static_cast<size_t>(img.w - mid) * 3);
                out_split[row + mid * 3 + 0] = out_split[row + mid * 3 + 1] = out_split[row + mid * 3 + 2] = 255;
            }
        }

        const std::vector<uint8_t>& frame_out = split ? out_split : out_a;
        st.flicker = frame_flicker(prev_out, frame_out);
        prev_out = frame_out;

        if (!output.empty()) {
            if (!writer.pipe && !writer.open(output, img.w, img.h, p.fps)) {
                std::cerr << "Failed to open output " << output << "\n";
                return 1;
            }
            writer.write(frame_out.data());
        }
        if (csv.is_open()) {
            csv << done << "," << st.lw_avg << "," << st.lw_smooth << ","
                << st.ms_total << "," << st.ms_gauss << "," << st.flicker << "\n";
        }
        sum_ms += st.ms_total;
        sum_g += st.ms_gauss;
        if (done > 0) sum_fl += st.flicker;
        ++done;
    }

#ifndef NO_CUDA
    free_cuda(gst_a);
    free_cuda(gst_b);
#endif
    writer.close();
    reader.close();

    if (done > 0) {
        double avg_ms = sum_ms / done;
        double avg_fl = (done > 1) ? (sum_fl / (done - 1)) : 0.0;
        std::cout << std::fixed << std::setprecision(2)
                  << "Done (" << (use_cuda ? "CUDA" : "CPU") << ", mode " << p.mode << ", " << done << " frames): "
                  << avg_ms << " ms (" << (1000.0 / avg_ms) << " FPS), gauss=" << (sum_g / done)
                  << " ms, flicker=" << std::setprecision(3) << avg_fl << "\n";
    }
    return 0;
}
