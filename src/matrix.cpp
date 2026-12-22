#include "matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>

namespace pmmb {

namespace {
constexpr std::size_t kCacheLineBytes = 64;

std::size_t round_up_alignment(std::size_t bytes, std::size_t align) {
    if (bytes == 0) {
        return align;
    }
    return ((bytes + align - 1) / align) * align;
}
} // namespace

Matrix::Matrix(std::size_t n) {
    allocate(n);
}

Matrix::~Matrix() {
    release();
}

Matrix::Matrix(const Matrix& other) {
    if (other.n_ > 0) {
        allocate(other.n_);
        std::memcpy(data_, other.data_, bytes());
    }
}

Matrix& Matrix::operator=(const Matrix& other) {
    if (this == &other) {
        return *this;
    }
    release();
    if (other.n_ > 0) {
        allocate(other.n_);
        std::memcpy(data_, other.data_, bytes());
    }
    return *this;
}

Matrix::Matrix(Matrix&& other) noexcept : n_(other.n_), data_(other.data_) {
    other.n_ = 0;
    other.data_ = nullptr;
}

Matrix& Matrix::operator=(Matrix&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    release();
    n_ = other.n_;
    data_ = other.data_;
    other.n_ = 0;
    other.data_ = nullptr;
    return *this;
}

void Matrix::allocate(std::size_t n) {
    if (n == 0) {
        n_ = 0;
        data_ = nullptr;
        return;
    }
    const std::size_t raw_bytes = n * n * sizeof(double);
    const std::size_t aligned_bytes = round_up_alignment(raw_bytes, kCacheLineBytes);
    void* ptr = std::aligned_alloc(kCacheLineBytes, aligned_bytes);
    if (!ptr) {
        throw std::bad_alloc();
    }
    n_ = n;
    data_ = static_cast<double*>(ptr);
    std::memset(data_, 0, aligned_bytes);
}

void Matrix::release() noexcept {
    if (data_) {
        std::free(data_);
        data_ = nullptr;
    }
    n_ = 0;
}

void Matrix::zero() noexcept {
    if (data_ && n_ > 0) {
        std::memset(data_, 0, bytes());
    }
}

void Matrix::fill_random(std::uint64_t seed, double min_val, double max_val) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(min_val, max_val);
    const std::size_t total = total_elements();
    for (std::size_t i = 0; i < total; ++i) {
        data_[i] = dist(rng);
    }
}

VerificationResult Matrix::verify(const Matrix& actual, const Matrix& reference,
                                  double abs_tol, double rel_tol) {
    VerificationResult res;
    if (actual.size() != reference.size()) {
        res.passed = false;
        return res;
    }

    const std::size_t n = actual.size();
    const double* a = actual.data();
    const double* r = reference.data();

    res.passed = true;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t idx = i * n + j;
            const double diff = std::abs(a[idx] - r[idx]);
            const double scale = std::max(1.0, std::max(std::abs(a[idx]), std::abs(r[idx])));
            const double rel = diff / scale;

            if (diff > res.max_abs_error) {
                res.max_abs_error = diff;
            }
            if (rel > res.max_rel_error) {
                res.max_rel_error = rel;
            }
            if (res.passed && diff > abs_tol && rel > rel_tol) {
                res.passed = false;
                res.mismatch_row = i;
                res.mismatch_col = j;
            }
        }
    }
    return res;
}

} // namespace pmmb
