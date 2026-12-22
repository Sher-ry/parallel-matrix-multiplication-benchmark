#ifndef PMMB_MATRIX_HPP
#define PMMB_MATRIX_HPP

#include <cstddef>
#include <cstdint>

namespace pmmb {

struct VerificationResult {
    bool passed = false;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    std::size_t mismatch_row = 0;
    std::size_t mismatch_col = 0;
};

/**
 * Contiguous 64-byte aligned row-major square matrix of doubles.
 * Alignment matches x86_64 cache-line size (64 B) and supports AVX2/FMA loads.
 */
class Matrix {
public:
    Matrix() = default;
    explicit Matrix(std::size_t n);
    ~Matrix();

    Matrix(const Matrix& other);
    Matrix& operator=(const Matrix& other);
    Matrix(Matrix&& other) noexcept;
    Matrix& operator=(Matrix&& other) noexcept;

    std::size_t size() const noexcept { return n_; }
    std::size_t total_elements() const noexcept { return n_ * n_; }
    std::size_t bytes() const noexcept { return n_ * n_ * sizeof(double); }

    double* data() noexcept { return data_; }
    const double* data() const noexcept { return data_; }

    double& at(std::size_t row, std::size_t col) noexcept { return data_[row * n_ + col]; }
    const double& at(std::size_t row, std::size_t col) const noexcept { return data_[row * n_ + col]; }

    void zero() noexcept;
    void fill_random(std::uint64_t seed, double min_val = -1.0, double max_val = 1.0);

    static VerificationResult verify(const Matrix& actual, const Matrix& reference,
                                     double abs_tol = 1e-7, double rel_tol = 1e-9);

private:
    std::size_t n_ = 0;
    double* data_ = nullptr;

    void allocate(std::size_t n);
    void release() noexcept;
};

} // namespace pmmb

#endif // PMMB_MATRIX_HPP
