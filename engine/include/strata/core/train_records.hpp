// Opt-in DFlash2 training records, bounded by the production prompt chunk.
#pragma once
#include "strata/core/layer.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/core/native_head.hpp"
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <vector>
#include <cstdio>
#include <sstream>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::core {
class TrainRecords {
    std::string dir_;
    std::ofstream taps_, final_, trace_;
    uint64_t signature_ = 1469598103934665603ULL;
    void hash(const void* ptr, size_t bytes) {
        const auto* p = (const uint8_t*) ptr;
        for (size_t i = 0; i < bytes; ++i) signature_ = (signature_ ^ p[i]) * 1099511628211ULL;
    }
    static bool sync_file(const std::string& path) {
#if defined(__linux__)
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        const bool ok = ::fsync(fd) == 0;
        ::close(fd); return ok;
#else
        return true;
#endif
    }
    bool replace_text(const std::string& name, const std::string& text) {
        const auto path = dir_ + "/" + name;
        { std::ofstream file(path + ".tmp"); file << text; file.flush(); if (!file) return false; }
        if (!sync_file(path + ".tmp")) return false;
        std::filesystem::rename(path + ".tmp", path);
        return sync_file(dir_);
    }
    int64_t tap_rows_ = 0, final_rows_ = 0;
    int64_t width_ = 0;
    std::vector<int> layers_;
    std::vector<float> host_;
    std::vector<uint16_t> half_;
    bool write(std::ofstream& file, const float* dev, int64_t rows, int64_t columns, std::string& err) {
        const size_t count = (size_t) rows * columns;
        host_.resize(count); half_.resize(count);
        if (cudaMemcpy(host_.data(), dev, count * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "train records: device copy failed"; return false;
        }
        for (size_t i = 0; i < count; ++i) half_[i] = strata::kernels::f16_from_f32(host_[i]);
        file.write((const char*) half_.data(), count * 2);
        if (!file) { err = "train records: disk write failed"; return false; }
        return true;
    }
public:
    std::vector<int64_t> documents;
    size_t done = 0;
    static bool embedding(const std::string& path, int64_t vocab, int64_t width, std::string& err) {
        const auto* embed = native_embed();
        if (!embed || std::filesystem::exists(path)) { err = "record embedding: missing native table or output already exists"; return false; }
        int32_t* ids = nullptr; float* values = nullptr;
        if (cudaMalloc((void**) &ids, 1024 * 4) != cudaSuccess || cudaMalloc((void**) &values, 1024 * width * 4) != cudaSuccess) {
            cudaFree(ids); cudaFree(values); err = "record embedding: allocation failed"; return false;
        }
        std::ofstream out(path, std::ios::binary);
        std::vector<int32_t> tokens(1024);
        std::vector<float> host((size_t) 1024 * width);
        std::vector<uint16_t> bits(host.size());
        bool ok = true;
        for (int64_t start = 0; start < vocab && ok; start += 1024) {
            const int64_t rows = std::min<int64_t>(1024, vocab - start);
            for (int64_t i = 0; i < rows; ++i) tokens[(size_t) i] = (int32_t) (start + i);
            ok = cudaMemcpy(ids, tokens.data(), rows * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            if (!ok) break;
            embed->gather_dev(ids, rows, values, nullptr);
            ok = cudaMemcpy(host.data(), values, rows * width * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
            for (int64_t i = 0; i < rows * width; ++i) bits[(size_t) i] = strata::kernels::bf16_from_f32(host[(size_t) i]);
            out.write((const char*) bits.data(), rows * width * 2);
            ok = ok && (bool) out;
        }
        cudaFree(ids); cudaFree(values);
        if (!ok) err = "record embedding: copy or disk write failed";
        return ok;
    }
    bool open(const std::string& dir, int64_t width, const std::vector<int>& layers,
              const std::string& configuration, std::string& err) {
        dir_ = dir; width_ = width; layers_ = layers;
        try {
            for (const auto& name : {"tokens.i32", "assistant.u8", "documents.i64"}) {
                std::ifstream input(dir + "/" + name, std::ios::binary);
                if (!input) { err = "train records: missing input array"; return false; }
                std::vector<char> buffer(1 << 20);
                while (input) { input.read(buffer.data(), buffer.size()); hash(buffer.data(), (size_t) input.gcount()); }
            }
            hash(configuration.data(), configuration.size());
            hash(&width, sizeof width); hash(layers.data(), layers.size() * sizeof(int));
            const auto db = std::filesystem::file_size(dir + "/documents.i64");
            if (db < 16 || db % 8) { err = "train records: bad document array"; return false; }
            documents.resize(db / 8);
            std::ifstream docs(dir + "/documents.i64", std::ios::binary);
            docs.read((char*) documents.data(), db);
            if (!docs || documents[0] != 0 || documents.back() < 1 ||
                std::filesystem::file_size(dir + "/tokens.i32") != (uint64_t) documents.back() * 4 ||
                std::filesystem::file_size(dir + "/assistant.u8") != (uint64_t) documents.back()) {
                err = "train records: input sizes/boundaries disagree"; return false;
            }
            for (size_t i = 1; i < documents.size(); ++i) if (documents[i] <= documents[i-1]) {
                err = "train records: empty or unordered document"; return false;
            }
            { // The common record arrays retain the requested document boundaries too.
                std::ofstream boundaries(dir + "/documents.bin", std::ios::binary);
                boundaries.write((const char*) documents.data(), db);
                if (!boundaries) { err = "train records: boundary write failed"; return false; }
            }
            int64_t trace_bytes = 0;
            if (std::filesystem::exists(dir + "/record-progress.txt")) {
                std::ifstream progress(dir + "/record-progress.txt");
                uint64_t signature;
                if (!(progress >> signature >> done >> trace_bytes) || signature != signature_ || done >= documents.size() || trace_bytes < 0) {
                    err = "train records: input/configuration differs from resume marker"; return false;
                }
            }
            tap_rows_ = final_rows_ = documents[done];
            for (const auto& entry : std::vector<std::pair<std::string, uint64_t>>{
                    {"taps.bin", (uint64_t) tap_rows_ * layers.size() * width * 2},
                    {"final.bin", (uint64_t) final_rows_ * width * 2},
                    {"proposals.txt", (uint64_t) trace_bytes}}) {
                const auto path = dir + "/" + entry.first;
                if (!std::filesystem::exists(path)) { std::ofstream create(path, std::ios::binary); }
                if (std::filesystem::file_size(path) < entry.second) { err = "train records: committed array was truncated"; return false; }
                std::filesystem::resize_file(path, entry.second);
            }
            taps_.open(dir + "/taps.bin", std::ios::binary | std::ios::app);
            final_.open(dir + "/final.bin", std::ios::binary | std::ios::app);
            trace_.open(dir + "/proposals.txt", std::ios::app);
            if (!taps_ || !final_ || !trace_) { err = "train records: cannot open outputs"; return false; }
            return metadata(err); // also repair metadata if a crash followed the durable marker
        } catch (const std::exception& e) { err = e.what(); return false; }
    }
    bool read(std::vector<int64_t>& tokens, int64_t vocab, std::string& err) {
        const int64_t start = documents[done], n = documents[done+1] - start;
        std::vector<int32_t> ids((size_t) n);
        std::vector<uint8_t> mask((size_t) n);
        std::ifstream input(dir_ + "/tokens.i32", std::ios::binary), assistant(dir_ + "/assistant.u8", std::ios::binary);
        input.seekg(start * 4); input.read((char*) ids.data(), n * 4);
        assistant.seekg(start); assistant.read((char*) mask.data(), n);
        if (!input || !assistant) { err = "train records: input read failed"; return false; }
        tokens.assign(ids.begin(), ids.end());
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] < 0 || ids[i] >= vocab || mask[i] > 1) {
            err = "train records: invalid token or assistant mask"; return false;
        }
        return true;
    }
    bool proposal(int64_t anchor, const int32_t* ids, const float* probabilities) {
        trace_ << documents[done] + anchor;
        for (int j = 0; j < 7; ++j) trace_ << ' ' << ids[j];
        for (int j = 0; j < 7; ++j) trace_ << ' ' << probabilities[j];
        trace_ << '\n'; return (bool) trace_;
    }
    bool taps(const float* dev, int64_t rows, int64_t pos, std::string& err) {
        if (documents[done] + pos != tap_rows_) { err = "train records: noncontiguous taps"; return false; }
        if (!write(taps_, dev, rows, width_ * layers_.size(), err)) return false;
        tap_rows_ += rows; return true;
    }
    bool final(const float* residual, int64_t rows, int64_t pos, const WeightTable& wt,
               const ModelGeometry& g, const BlockBuffers& scratch, void* stream, std::string& err) {
        if (documents[done] + pos != final_rows_) { err = "train records: noncontiguous final states"; return false; }
        // The same final HC mixer as the verifier head, without the vocabulary GEMV.
        std::vector<float> states((size_t) rows * width_);
        for (int64_t r = 0; r < rows; ++r) {
            BlockBuffers bb = scratch;
            bb.R = const_cast<float*>(residual) + r * g.hc * g.n_embd;
            if (!lm_head_mix(wt, g, bb, stream, err)) return false;
            cudaMemcpyAsync(states.data() + r * width_, bb.mixed, width_ * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
        }
        if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) { err = "train records: final mixer failed"; return false; }
        half_.resize(states.size());
        for (size_t i = 0; i < states.size(); ++i) half_[i] = strata::kernels::f16_from_f32(states[i]);
        final_.write((const char*) half_.data(), half_.size() * 2);
        if (!final_) { err = "train records: final write failed"; return false; }
        final_rows_ += rows; return true;
    }
    bool metadata(std::string& err) {
        std::ostringstream meta;
        meta << "{\"version\":1,\"positions\":" << documents.back() << ",\"width\":" << width_
             << ",\"taps\":" << layers_.size() << ",\"documents\":" << documents.size()-1
             << ",\"complete_documents\":" << done << ",\"target_layer_ids\":[";
        for (size_t i = 0; i < layers_.size(); ++i) meta << (i ? "," : "") << layers_[i];
        if (!replace_text("meta.json", meta.str() + "]}\n")) { err = "train records: metadata write failed"; return false; }
        return true;
    }
    bool commit(std::string& err) {
        if (tap_rows_ != documents[done+1] || final_rows_ != documents[done+1]) { err = "train records: incomplete document"; return false; }
        taps_.flush(); final_.flush(); trace_.flush();
        if (!taps_ || !final_ || !trace_) { err = "train records: flush failed"; return false; }
        for (const auto& name : {"taps.bin", "final.bin", "proposals.txt"}) if (!sync_file(dir_ + "/" + name)) {
            err = "train records: fsync failed"; return false;
        }
        const auto marker = std::to_string(signature_) + " " + std::to_string(done + 1) + " " + std::to_string((int64_t) trace_.tellp()) + "\n";
        if (!replace_text("record-progress.txt", marker)) { err = "train records: marker write failed"; return false; }
        ++done;
        return metadata(err);
    }
};
} // namespace strata::core
